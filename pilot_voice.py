#!/usr/bin/env python3
"""
pilot_voice.py - local voice commands for pilot.py (no cloud, no API, no per-use cost)
=====================================================================================

Pipeline (all on this machine):

  microphone -> Vosk (speech-to-text) -> exact phrase?  ........ run it
                                      -> "control <key>" ....... press that combo
                                      -> embedding match ....... run the closest command
                                         (Ollama embedding model, or your fine-tuned
                                          sentence-transformers model)

* Vosk runs twice per utterance at most: first limited to your command phrases (accurate, cheap),
  then as free speech for misses (or every active utterance with --voice-verbose).
* Prints command guesses, fallback transcripts, and match results, including rejected speech.
* Say "dictate", then speak and pause: local Whisper transcribes and inserts that phrase.
* "Talk to the hand": face an open palm with fingers spread toward the camera to mute audio.
* Commands live in commands.json next to pilot.py and hot-reload when you save the file.

Needs:  pip install vosk sounddevice          (+ Ollama with an embedding model for fuzzy matching:
                                                `ollama pull all-minilm`)
The Vosk model (~40 MB) and the MediaPipe hand model (~8 MB) download automatically on first use.
"""
from __future__ import annotations

import difflib
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from pilot_apps import AppCatalog, AppEntry, launch_app
from pilot_dictation import (DEFAULT_WHISPER_MODEL, LiveAgreementTracker, LiveDictationBuffer,
                             LocalMoonshine, LocalWhisper, SpeechBuffer, clean_dictation_text,
                             ensure_silero_vad, foreground_window, strip_stop_phrase, type_text,
                             window_title)
from pilot_paths import APP_DIR, cached_data

VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"
VOSK_MODEL_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL_NAME}.zip"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
HAND_MODEL_PATH = APP_DIR / "hand_landmarker.task"
SAMPLE_RATE = 16000
BLOCK = 1000                      # samples per audio block (0.0625 s)

# --------------------------------------------------------------------------- #
# text + key helpers
# --------------------------------------------------------------------------- #
BUILTINS = {"pause_listener", "resume_listener", "stop_all", "pause_pilot", "resume_pilot",
            "recenter", "dictate", "recal", "wink", "input",
            "show_numbers", "hide_numbers", "click_number", "click_element",
            "mouse_down", "mouse_up", "swap_eyes"}
ACTION_KINDS = ("keys", "text", "run", "app", "scroll", "hscroll", "autoscroll", "mouse", "builtin")
OPEN_APP_PREFIXES = ("open", "launch", "start")

# Names accepted in commands.json -> pyautogui key names.
KEY_ALIASES = {
    "control": "ctrl", "windows": "win", "escape": "esc", "return": "enter", "del": "delete",
    "equals": "=", "equal": "=", "plus": "=", "minus": "-", "dash": "-", "hyphen": "-",
    "comma": ",", "period": ".", "dot": ".", "slash": "/", "forwardslash": "/",
    "backslash": "\\", "semicolon": ";", "quote": "'", "apostrophe": "'",
    "backtick": "`", "grave": "`", "lbracket": "[", "rbracket": "]",
    "mute": "volumemute", "menu": "apps", "context": "apps", "break": "pause",
    "capslock": "capslock", "numlock": "numlock", "scrolllock": "scrolllock",
    "printscreen": "printscreen", "mediastop": "stop",
}
NAMED_KEYS = {
    "ctrl", "alt", "shift", "win", "enter", "tab", "esc", "space", "backspace", "delete", "insert",
    "home", "end", "pageup", "pagedown", "up", "down", "left", "right",
    "capslock", "numlock", "scrolllock", "printscreen", "pause", "apps",
    "volumeup", "volumedown", "volumemute", "playpause", "nexttrack", "prevtrack", "stop",
    "=", "-", ",", ".", "/", "\\", ";", "'", "`", "[", "]",
}


def norm_text(s: str) -> str:
    s = s.lower().replace("[unk]", " ")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_LEADING_WRAPPERS = (
    "hey pilot", "ok pilot", "okay pilot", "pilot",
    "please", "can you", "could you", "would you",
    "go ahead and", "go ahead", "just",
)
_TRAILING_WRAPPERS = ("please", "for me", "thanks", "thank you")


def strip_command_wrappers(text: str) -> str:
    """Strip wake-word and polite wrappers on short utterances (<= 10 words)."""
    t = norm_text(text)
    if not t:
        return ""
    if len(t.split()) > 10:
        return t
    for _ in range(3):
        changed = False
        for w in _LEADING_WRAPPERS:
            if t.startswith(w + " ") and len(t) > len(w) + 1:
                t = t[len(w) + 1:].strip()
                changed = True
                break
        if not changed:
            break
    for _ in range(2):
        changed = False
        for w in _TRAILING_WRAPPERS:
            if t.endswith(" " + w) and len(t) > len(w) + 1:
                t = t[:-(len(w) + 1)].strip()
                changed = True
                break
        if not changed:
            break
    return t


def norm_key(name: str) -> str:
    n = KEY_ALIASES.get(name.strip().lower(), name.strip().lower())
    if n in NAMED_KEYS or re.fullmatch(r"[a-z0-9]", n) or re.fullmatch(r"f([1-9]|1[0-9]|2[0-4])", n):
        return n
    raise ValueError(f"unknown key '{name}'")


# Basic "control <letter>" shortcuts ---------------------------------------- #
# Speech engines hear letter names as words ("control see" -> ctrl+c).
LETTER_WORDS = {"see": "c", "sea": "c", "bee": "b", "be": "b", "are": "r", "you": "u", "why": "y",
                "tea": "t", "eye": "i", "oh": "o", "pea": "p", "queue": "q", "cue": "q", "ex": "x",
                "dee": "d", "gee": "g", "jay": "j", "kay": "k", "el": "l", "em": "m", "en": "n",
                "ess": "s", "double you": "w", "vee": "v", "zee": "z", "zed": "z", "aitch": "h",
                "ay": "a", "eff": "f"}


MODIFIER_WORDS = {
    "control": "ctrl", "ctrl": "ctrl",
    "shift": "shift",
    "alt": "alt", "option": "alt",
    "windows": "win", "win": "win",
}
DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    **{str(d): str(d) for d in range(10)},
}
FN_WORDS = {
    **{f"f{n}": f"f{n}" for n in range(1, 13)},
    **{f"f {n}": f"f{n}" for n in range(1, 13)},
    **{f"f {w}": f"f{n}" for n, w in enumerate(
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"), 1)},
    **{f"eff {w}": f"f{n}" for n, w in enumerate(
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"), 1)},
}
SPOKEN_NAMED_KEYS = {
    "enter": "enter", "return": "enter", "tab": "tab", "escape": "esc", "esc": "esc",
    "space": "space", "space bar": "space", "spacebar": "space",
    "backspace": "backspace", "back space": "backspace",
    "delete": "delete", "del": "delete", "insert": "insert",
    "home": "home", "end": "end",
    "page up": "pageup", "pageup": "pageup", "page down": "pagedown", "pagedown": "pagedown",
    "up": "up", "arrow up": "up", "up arrow": "up",
    "down": "down", "arrow down": "down", "down arrow": "down",
    "left": "left", "arrow left": "left", "left arrow": "left",
    "right": "right", "arrow right": "right", "right arrow": "right",
    "caps lock": "capslock", "capslock": "capslock",
    "num lock": "numlock", "numlock": "numlock",
    "scroll lock": "scrolllock", "scrolllock": "scrolllock",
    "print screen": "printscreen", "printscreen": "printscreen",
    "pause": "pause", "break": "pause", "menu": "apps", "apps": "apps",
    "minus": "-", "dash": "-", "hyphen": "-",
    "equals": "=", "equal": "=", "plus": "=",
    "comma": ",", "period": ".", "dot": ".",
    "slash": "/", "forward slash": "/",
    "backslash": "\\", "back slash": "\\",
    "semicolon": ";", "semi colon": ";",
    "apostrophe": "'", "single quote": "'", "quote": "'",
    "backtick": "`", "back tick": "`", "grave": "`",
    "open bracket": "[", "left bracket": "[", "lbracket": "[",
    "close bracket": "]", "right bracket": "]", "rbracket": "]",
}
CONTROL_LETTERS = {**{chr(c): chr(c) for c in range(ord("a"), ord("z") + 1)}, **LETTER_WORDS}
ALL_SPOKEN_KEYS = {**CONTROL_LETTERS, **DIGIT_WORDS, **FN_WORDS, **SPOKEN_NAMED_KEYS}
PRESS_ONLY_KEYS = {**ALL_SPOKEN_KEYS, **MODIFIER_WORDS}
CONTROL_PHRASES = [f"control {letter}" for letter in CONTROL_LETTERS]
PRESS_KEY_PHRASES = (
    [f"press {k}" for k in list(CONTROL_LETTERS) + list(DIGIT_WORDS) + list(FN_WORDS)]
    + [f"press {k}" for k in (
        "enter", "tab", "escape", "space", "backspace", "back space", "delete", "insert",
        "home", "end", "page up", "page down", "up", "down", "left", "right",
        "caps lock", "num lock", "scroll lock", "print screen", "pause", "menu",
        "backslash", "back slash", "slash", "minus", "equals", "comma", "period",
        "semicolon", "apostrophe", "backtick", "open bracket", "close bracket",
        "control", "shift", "alt", "windows",
    )]
)


def parse_combo(text: str) -> Optional[list[str]]:
    """'control shift tea' -> ['ctrl', 'shift', 't']; supports 1-4 unique modifiers + any keyboard key."""
    tokens = norm_text(text).split()
    if len(tokens) < 2:
        return None
    mods: list[str] = []
    idx = 0
    while idx < len(tokens) and tokens[idx] in MODIFIER_WORDS:
        mod = MODIFIER_WORDS[tokens[idx]]
        if mod in mods:
            return None
        mods.append(mod)
        idx += 1
    if not 1 <= len(mods) <= 4 or idx >= len(tokens):
        return None
    key = ALL_SPOKEN_KEYS.get(" ".join(tokens[idx:]))
    if not key:
        return None
    if set(mods) == {"ctrl", "alt"} and key == "delete":
        return None  # Windows SAS cannot be simulated via SendInput
    return [*mods, key]


def parse_press_key(text: str) -> Optional[str]:
    """'press a', 'press seven', 'press back slash', 'press f four' -> normalized pyautogui key."""
    tokens = norm_text(text).split()
    if len(tokens) < 2 or tokens[0] not in ("press", "key"):
        return None
    return PRESS_ONLY_KEYS.get(" ".join(tokens[1:]))


def parse_app_command(text: str, catalog: Optional[AppCatalog]) -> Optional[AppEntry]:
    if catalog is None:
        return None
    parts = norm_text(text).split(maxsplit=1)
    if len(parts) != 2 or parts[0] not in OPEN_APP_PREFIXES:
        return None
    return catalog.resolve(parts[1])


_UNITS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "to": 2, "too": 2, "for": 4, "won": 1,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_CLICK_STOP_TARGETS = frozenset({"here", "that", "this", "it", "there", "now", "me", "button", "link"})
CLICK_NUMBER_PHRASES = [f"click {w}" for w in (
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "twenty one", "twenty two", "twenty three",
    "twenty four", "twenty five", "twenty six", "twenty seven", "twenty eight", "twenty nine", "thirty",
)]


def _parse_number_words(phrase: str) -> Optional[int]:
    p = norm_text(phrase)
    if not p:
        return None
    if p.isdigit():
        n = int(p)
        return n if 1 <= n <= 99 else None
    toks = p.split()
    if len(toks) == 1:
        val = _UNITS.get(toks[0]) or _TENS.get(toks[0])
        return val if val and 1 <= val <= 99 else None
    if len(toks) == 2 and toks[0] in _TENS and toks[1] in _UNITS and _UNITS[toks[1]] < 10:
        return _TENS[toks[0]] + _UNITS[toks[1]]
    return None


def parse_click_number(text: str) -> Optional[int]:
    tokens = norm_text(text).split()
    if len(tokens) < 2 or tokens[0] not in ("click", "number", "press"):
        return None
    return _parse_number_words(" ".join(tokens[1:]))


def parse_click_element(text: str) -> Optional[str]:
    norm = norm_text(text)
    if not norm.startswith("click "):
        return None
    target = norm[6:].strip()
    if not target or len(target) < 2 or target in _CLICK_STOP_TARGETS:
        return None
    if target in ("left", "right", "middle", "double", "triple", "here"):
        return None
    if _parse_number_words(target) is not None:
        return None
    return target


# --------------------------------------------------------------------------- #
# commands.json
# --------------------------------------------------------------------------- #
@dataclass
class Command:
    phrase: str
    action: dict
    keys: list
    fuzzy: bool = True

    @property
    def builtin(self) -> Optional[str]:
        return self.action.get("builtin")


def compile_command(phrase: str, action) -> Command:
    if not isinstance(action, dict):
        raise ValueError("must be an object")
    if not any(k in action for k in ACTION_KINDS):
        raise ValueError("needs one of " + ", ".join(ACTION_KINDS))
    keys = []
    if "keys" in action:
        raw = action["keys"]
        for combo in (raw if isinstance(raw, list) else [raw]):
            keys.append([norm_key(k) for k in str(combo).split("+")])
    if "builtin" in action and action["builtin"] not in BUILTINS:
        raise ValueError(f"unknown builtin '{action['builtin']}'")
    if "mouse" in action and action["mouse"] not in ("left", "right", "middle", "double", "triple"):
        raise ValueError(f"unknown mouse action '{action['mouse']}'")
    for k in ("scroll", "hscroll", "autoscroll"):
        if k in action:
            int(action[k])
    return Command(phrase, action, keys, bool(action.get("fuzzy", True)))


def load_commands(path: Path):
    """-> (table {normalised phrase or alias: Command}, settings dict, [problems])"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    table: dict[str, Command] = {}
    problems: list[str] = []
    for phrase, action in data.get("commands", {}).items():
        key = norm_text(phrase)
        if not key:
            continue
        try:
            cmd = compile_command(key, action)
        except Exception as e:  # noqa: BLE001
            problems.append(f"'{phrase}': {e}")
            continue
        table[key] = cmd
        for alias in action.get("aliases", []):
            alias_key = norm_text(str(alias))
            if alias_key:
                table.setdefault(alias_key, cmd)
    return table, data.get("settings", {}), problems


# --------------------------------------------------------------------------- #
# embeddings (fuzzy matching)
# --------------------------------------------------------------------------- #
def _unit_rows(E) -> np.ndarray:
    E = np.asarray(E, dtype=np.float32)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


class OllamaEmbedder:
    """Local Ollama server (default http://127.0.0.1:11434). `ollama pull all-minilm` first."""

    def __init__(self, model="all-minilm", host="http://127.0.0.1:11434"):
        self.model, self.host = model, host.rstrip("/")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never via a proxy

    def embed(self, texts: list[str]) -> np.ndarray:
        body = json.dumps({"model": self.model, "input": texts, "keep_alive": "30m"}).encode()
        req = urllib.request.Request(self.host + "/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
        with self._opener.open(req, timeout=8) as r:
            return _unit_rows(json.load(r)["embeddings"])

    def __str__(self):
        return f"ollama:{self.model}"


class STEmbedder:
    """sentence-transformers model on disk or the Hugging Face hub - e.g. your fine-tuned weights."""

    def __init__(self, name_or_path: str):
        from sentence_transformers import SentenceTransformer
        self.name = name_or_path
        self.model = SentenceTransformer(name_or_path)

    def embed(self, texts: list[str]) -> np.ndarray:
        return _unit_rows(self.model.encode(texts, normalize_embeddings=True))

    def __str__(self):
        return f"sentence-transformers:{self.name}"


def make_embedder(backend: str, model: str):
    if backend == "none":
        return None
    if backend == "st":
        return STEmbedder(model)
    return OllamaEmbedder(model)


# --------------------------------------------------------------------------- #
# routing: text -> command
# --------------------------------------------------------------------------- #
@dataclass
class Resolved:
    label: str
    command: Command
    how: str            # exact | combo | fuzzy
    score: float = 1.0


_MEMORY_TTL_S = 20.0
_UNREPEATABLE_BUILTINS = frozenset({
    "stop_all", "pause_listener", "resume_listener", "pause_pilot",
    "resume_pilot", "dictate", "recal", "wink", "show_numbers", "hide_numbers",
    "click_number", "click_element", "mouse_down", "mouse_up", "swap_eyes",
})
_UNREPEATABLE_PHRASES = frozenset({
    "close window", "delete line", "delete to end", "delete to start",
})
_SCROLL_CONTINUATIONS = frozenset({
    "some more", "more", "a bit more", "bit more", "a little more", "little more",
    "a lot more", "lot more", "way more", "much more", "even more", "further",
    "keep going", "other way", "the other way", "opposite way", "opposite", "reverse",
    "go further", "go more",
})
_REPEAT_PHRASES = frozenset({
    "do that again", "repeat that", "repeat", "one more time", "do it again",
    "again", "same again", "do that twice", "repeat that twice", "repeat twice",
})
_REPEAT_WORD_COUNTS = {
    "once": 1, "twice": 2, "double": 2,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
}


def _extract_count(tokens: list[str], lo: int = 1, hi: int = 30) -> Optional[int]:
    for tok in tokens:
        if tok.isdigit():
            n = int(tok)
            if lo <= n <= hi:
                return n
        val = _UNITS.get(tok) or _TENS.get(tok)
        if val is not None and lo <= val <= hi:
            return val
    return None


def _is_safe_repeatable(cmd: Command) -> bool:
    if cmd.builtin and cmd.builtin in _UNREPEATABLE_BUILTINS:
        return False
    if cmd.phrase in _UNREPEATABLE_PHRASES:
        return False
    a = cmd.action
    if "run" in a or "app" in a:
        return False
    if cmd.keys and any(set(k) >= {"alt", "f4"} for k in cmd.keys):
        return False
    return any(k in a for k in ("keys", "scroll", "hscroll", "mouse"))


_ASR_LEADIN_WORDS = frozenset({"a", "an", "the", "uh", "um", "ah", "oh", "er", "so", "well", "now"})
_CLOSE_EXCLUDED_PHRASES = frozenset({
    "close window", "close tab", "close pilot", "delete", "delete key", "delete that",
    "delete word", "delete forward", "delete line", "delete to end",
    "delete to start", "cut", "cut that", "media stop",
})


def _strip_asr_leadin(clean: str) -> str:
    tokens = clean.split()
    if len(tokens) >= 2 and tokens[0] in _ASR_LEADIN_WORDS:
        return " ".join(tokens[1:])
    return clean


def _join_prefix_compounds(text: str) -> str:
    return re.sub(r"\b(re|un) ([a-z]{3,})\b", r"\1\2", text)


def _phonetic_word(word: str) -> str:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    w = w.replace("ph", "f").replace("kn", "n").replace("wr", "r").replace("wh", "w").replace("qu", "kw")
    w = w.replace("ck", "k").replace("q", "k")
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k")
    w = w.replace("x", "ks").replace("z", "s").replace("v", "f").replace("d", "t").replace("b", "p")
    w = w.replace("aw", "o").replace("au", "o").replace("ou", "o")
    w = w.replace("ee", "i").replace("ea", "i").replace("ie", "i")
    if len(w) >= 4 and w.endswith("e"):
        w = w[:-1]
    # Collapse consecutive duplicate characters.
    out = [w[0]]
    for ch in w[1:]:
        if ch != out[-1]:
            out.append(ch)
    head = out[0]
    tail = "".join(ch for ch in out[1:] if ch not in "aeiou")
    return head + tail


def _phonetic_key(text: str) -> str:
    return " ".join(_phonetic_word(tok) for tok in text.split() if tok)


class Router:
    def __init__(self, table, embedder=None, min_sim=0.60, margin=0.04, max_words=6, verbose=False,
                 app_catalog: Optional[AppCatalog] = None):
        self.embedder, self.min_sim, self.margin = embedder, min_sim, margin
        self.max_words, self.verbose = max_words, verbose
        self.app_catalog = app_catalog
        self.table: dict[str, Command] = {}
        self._close_candidates: list[tuple[str, list[str], str, str, Command]] = []
        self._index = None
        self.index_state = "off" if embedder is None else "building"
        self._warned = False
        self._last_scroll: Optional[tuple[str, int, float]] = None
        self._last_volume: Optional[tuple[str, int, float]] = None
        self._last_cmd: Optional[tuple[Command, float]] = None
        self.set_commands(table)

    def _remember(self, res: Optional[Resolved]) -> Optional[Resolved]:
        if res is None:
            return None
        now = time.monotonic()
        a = res.command.action
        if "scroll" in a:
            v = int(a["scroll"])
            if v != 0:
                self._last_scroll = ("scroll", v, now)
        elif "hscroll" in a:
            v = int(a["hscroll"])
            if v != 0:
                self._last_scroll = ("hscroll", v, now)
        elif "autoscroll" in a:
            v = int(a["autoscroll"])
            if v != 0:
                self._last_scroll = ("scroll", (1 if v > 0 else -1) * max(1, abs(v)), now)
        if res.command.keys and len(res.command.keys) == 1 and res.command.keys[0] in (["volumeup"], ["volumedown"]):
            try:
                rep = max(1, int(a.get("repeat", 1)))
            except (TypeError, ValueError):
                rep = 1
            self._last_volume = (res.command.keys[0][0], rep, now)
        if _is_safe_repeatable(res.command):
            self._last_cmd = (res.command, now)
        return res

    def _fresh_scroll(self) -> Optional[tuple[str, int]]:
        if self._last_scroll is None:
            return None
        axis, amt, ts = self._last_scroll
        return (axis, amt) if (time.monotonic() - ts) <= _MEMORY_TTL_S else None

    def _fresh_volume(self) -> Optional[tuple[str, int]]:
        if self._last_volume is None:
            return None
        key, rep, ts = self._last_volume
        return (key, rep) if (time.monotonic() - ts) <= _MEMORY_TTL_S else None

    def _fresh_cmd(self) -> Optional[Command]:
        if self._last_cmd is None:
            return None
        cmd, ts = self._last_cmd
        return cmd if (time.monotonic() - ts) <= _MEMORY_TTL_S else None

    def _parse_scroll_intent(self, clean: str, tokens: list[str]) -> Optional[Resolved]:
        tok_set = set(tokens)
        has_scroll = bool(tok_set & {"scroll", "scrolling"})
        last = self._fresh_scroll()
        if not has_scroll:
            if last is None or clean not in _SCROLL_CONTINUATIONS:
                return None

        if has_scroll and tok_set & {"stop", "halt", "quit"}:
            cmd = Command("stop scrolling", {"autoscroll": 0}, [], False)
            return Resolved(cmd.phrase, cmd, "intent")

        if has_scroll and "all the way" in clean:
            if tok_set & {"down", "bottom", "end"}:
                cmd = Command("go to bottom", {"keys": "ctrl+end"}, [["ctrl", "end"]], False)
                return Resolved(cmd.phrase, cmd, "intent")
            if tok_set & {"up", "top", "start"}:
                cmd = Command("go to top", {"keys": "ctrl+home"}, [["ctrl", "home"]], False)
                return Resolved(cmd.phrase, cmd, "intent")

        # Determine axis and sign.
        explicit_dir: Optional[tuple[str, int]] = None
        if tok_set & {"down", "lower", "bottom", "below"}:
            explicit_dir = ("scroll", -1)
        elif tok_set & {"up", "higher", "top", "above"}:
            explicit_dir = ("scroll", 1)
        elif "left" in tok_set:
            explicit_dir = ("hscroll", -1)
        elif "right" in tok_set:
            explicit_dir = ("hscroll", 1)

        reverse = bool(tok_set & {"opposite", "reverse", "back"}) or "other way" in clean
        if explicit_dir is not None:
            axis, sign = explicit_dir
        elif reverse and last is not None:
            axis, last_amt = last
            sign = -1 if last_amt > 0 else 1
        elif last is not None:
            axis, last_amt = last
            sign = 1 if last_amt > 0 else -1
        elif has_scroll:
            axis, sign = ("scroll", -1)
        else:
            return None

        if has_scroll and axis == "scroll" and (tok_set & {"keep", "continuous", "auto"}):
            mag = 3 if (tok_set & {"fast", "lot", "quick", "quickly"}) else 1
            dir_word = "up" if sign > 0 else "down"
            cmd = Command(f"scroll {dir_word} fast" if mag == 3 else f"keep scrolling {dir_word}",
                          {"autoscroll": sign * mag}, [], False)
            return Resolved(cmd.phrase, cmd, "intent")

        # Determine magnitude (with 2x memory on "more" / "some more" / "further" / "twice").
        explicit_n = _extract_count(tokens, lo=1, hi=30)
        wants_more = bool(tok_set & {"more", "further", "extra", "twice", "double", "harder"})
        big_words = tok_set & {"lot", "far", "big", "fast", "much", "bunch"}
        if "way" in tok_set and "other way" not in clean and "opposite way" not in clean:
            big_words = big_words | {"way"}
        if explicit_n is not None:
            mag = explicit_n
        elif wants_more and last is not None:
            base = max(1, abs(last[1]))
            if tok_set & {"lot", "much", "really"} or ("way" in big_words):
                mag = min(30, max(10, base * 3))
            elif tok_set & {"little", "bit", "tiny", "slightly"}:
                mag = min(20, base)
            else:
                mag = min(30, base * 2)
        elif big_words:
            mag = 10
        elif tok_set & {"little", "bit", "tiny", "slightly", "slowly"}:
            mag = 1
        else:
            mag = 3

        val = sign * mag
        dir_word = ("up" if sign > 0 else "down") if axis == "scroll" else ("right" if sign > 0 else "left")
        label = f"scroll {dir_word} {mag}"
        return Resolved(label, Command(label, {axis: val}, [], False), "intent")

    def _parse_volume_intent(self, tokens: list[str]) -> Optional[Resolved]:
        tok_set = set(tokens)
        if not (tok_set & {"volume", "sound", "audio", "louder", "quieter", "softer"}):
            return None
        if tok_set & {"mute", "silence", "unmute"}:
            cmd = Command("mute", {"keys": "mute"}, [["volumemute"]], False)
            return Resolved(cmd.phrase, cmd, "intent")
        last = self._fresh_volume()
        if tok_set & {"up", "louder", "higher", "raise", "increase"}:
            key = "volumeup"
        elif tok_set & {"down", "quieter", "lower", "softer", "decrease", "quiet"}:
            key = "volumedown"
        elif last is not None:
            key = last[0]
        else:
            return None
        explicit_n = _extract_count(tokens, lo=1, hi=25)
        if explicit_n is not None:
            rep = explicit_n
        elif (tok_set & {"more", "twice", "double"}) and last is not None:
            rep = min(25, max(2, last[1] * 2))
        elif tok_set & {"lot", "much", "way", "bunch"}:
            rep = 15
        elif tok_set & {"little", "bit", "tiny", "slightly"}:
            rep = 2
        else:
            rep = 5
        label = f"{'volume up' if key == 'volumeup' else 'volume down'} {rep}"
        return Resolved(label, Command(label, {"keys": key, "repeat": rep}, [[key]], False), "intent")

    def _parse_zoom_intent(self, tokens: list[str]) -> Optional[Resolved]:
        if "zoom" not in tokens:
            return None
        tok_set = set(tokens)
        if tok_set & {"reset", "normal", "default", "100"}:
            return Resolved("reset zoom", Command("reset zoom", {"keys": "ctrl+0"}, [["ctrl", "0"]], False), "intent")
        if tok_set & {"in", "closer", "bigger", "more"}:
            key = "="
            name = "zoom in"
        elif tok_set & {"out", "smaller", "less"}:
            key = "-"
            name = "zoom out"
        else:
            return None
        explicit_n = _extract_count(tokens, lo=1, hi=6)
        if explicit_n is not None:
            rep = explicit_n
        elif tok_set & {"lot", "way", "much"}:
            rep = 3
        elif tok_set & {"more", "twice", "double"}:
            rep = 2
        else:
            rep = 1
        label = f"{name} {rep}" if rep > 1 else name
        return Resolved(label, Command(label, {"keys": f"ctrl+{key}", "repeat": rep}, [["ctrl", key]], False), "intent")

    def _parse_repeat_suffix(self, tokens: list[str]) -> Optional[Resolved]:
        if len(tokens) < 2:
            return None
        # Match "<known_command> twice", "<known_command> 3 times", "<known_command> 4".
        count: Optional[int] = None
        base_tokens = tokens
        if tokens[-1] == "times" and len(tokens) >= 3:
            raw_n = tokens[-2]
            if raw_n.isdigit():
                count = int(raw_n)
            else:
                count = _REPEAT_WORD_COUNTS.get(raw_n)
            base_tokens = tokens[:-2]
        elif tokens[-1] in ("twice", "double"):
            count = 2
            base_tokens = tokens[:-1]
        elif tokens[-1].isdigit():
            count = int(tokens[-1])
            base_tokens = tokens[:-1]
        if count is None or not base_tokens or not 1 <= count <= 15:
            return None
        base_phrase = " ".join(base_tokens)
        cmd = self.table.get(base_phrase)
        if cmd is None or not _is_safe_repeatable(cmd):
            return None
        a = dict(cmd.action)
        if "scroll" in a:
            a["scroll"] = max(-30, min(30, int(a["scroll"]) * count))
            label = f"{cmd.phrase} {count}x"
            return Resolved(label, Command(label, a, [], False), "intent")
        if "hscroll" in a:
            a["hscroll"] = max(-30, min(30, int(a["hscroll"]) * count))
            label = f"{cmd.phrase} {count}x"
            return Resolved(label, Command(label, a, [], False), "intent")
        if cmd.keys:
            base_rep = int(a.get("repeat", 1))
            a["repeat"] = min(15, max(1, base_rep * count))
            label = f"{cmd.phrase} {count}x"
            return Resolved(label, Command(label, a, list(cmd.keys), False), "intent")
        return None

    def _parse_natural(self, clean: str, had_wake: bool = False) -> Optional[Resolved]:
        tokens = clean.split()
        if not 1 <= len(tokens) <= 9:
            return None
        # E. Repeat last safe command ("do that again", "repeat that", etc.)
        if clean in _REPEAT_PHRASES or (had_wake and clean == "again"):
            last_cmd = self._fresh_cmd()
            if last_cmd is None:
                return None
            a = dict(last_cmd.action)
            if "twice" in tokens:
                if "scroll" in a:
                    a["scroll"] = max(-30, min(30, int(a["scroll"]) * 2))
                elif "hscroll" in a:
                    a["hscroll"] = max(-30, min(30, int(a["hscroll"]) * 2))
                elif last_cmd.keys:
                    a["repeat"] = min(15, max(1, int(a.get("repeat", 1)) * 2))
            return Resolved(f"repeat {last_cmd.phrase}", Command(last_cmd.phrase, a, list(last_cmd.keys), False), "intent")
        # A. Flexible scroll intent with 2x "more" memory (run before repeat suffix so "scroll down 7" = -7)
        scr = self._parse_scroll_intent(clean, tokens)
        if scr is not None:
            return scr
        # B. Flexible volume intent
        vol = self._parse_volume_intent(tokens)
        if vol is not None:
            return vol
        # C. Flexible zoom intent
        zm = self._parse_zoom_intent(tokens)
        if zm is not None:
            return zm
        # D. Repeated known command ("undo 3 times", "backspace twice")
        rep = self._parse_repeat_suffix(tokens)
        if rep is not None:
            return rep
        return None

    def set_commands(self, table):
        self.table = table
        self._close_candidates = [
            (key, toks, "".join(toks), _phonetic_key(key), cmd)
            for key, cmd in table.items()
            if len(key) >= 5 and key not in _CLOSE_EXCLUDED_PHRASES and cmd.phrase not in _CLOSE_EXCLUDED_PHRASES
            for toks in (key.split(),)
        ]
        self._index = None
        if self.embedder is not None:
            self.index_state = "building"
            threading.Thread(target=self._build_index, args=(table,), daemon=True).start()

    def _build_index(self, table):
        try:
            keys = [p for p, c in table.items() if c.fuzzy]
            if not keys:
                if table is self.table:
                    self._index = None
                    self.index_state = "ready"
                return
            M = np.vstack([self.embedder.embed(keys[i:i + 64]) for i in range(0, len(keys), 64)])
            if table is self.table:                      # ignore if the table was reloaded meanwhile
                self._index = (keys, M, [table[k].phrase for k in keys])
                self.index_state = "ready"
        except Exception as e:  # noqa: BLE001
            if table is self.table:
                self.index_state = f"unavailable ({e})"
                print(f"[voice] fuzzy matching off: {e}")

    def _close_match(self, clean: str, had_wake: bool = False) -> Optional[Resolved]:
        if not clean or len(clean) < 5 or len(clean) > 32:
            return None
        tokens = clean.split()
        if not 1 <= len(tokens) <= 4:
            return None
        compact = "".join(tokens)
        q_phon = _phonetic_key(clean)
        q_phon_compact = _phonetic_key(compact)
        q_first_phon = _phonetic_key(tokens[0]) if len(tokens) == 2 else ""
        sm = difflib.SequenceMatcher

        best_score = -1.0
        second_score = -1.0
        best_cmd: Optional[Command] = None
        best_by_phrase: dict[str, tuple[float, Command]] = {}
        is_single = len(tokens) == 1
        matched_split_single = False

        for cand_key, cand_toks, cand_compact, cand_phon, cmd in self._close_candidates:
            if len(cand_toks) == len(tokens):
                if is_single and (len(clean) < 6 or len(cand_key) < 6):
                    continue
                if len(tokens) == 2 and tokens[1] == "pilot" and cand_toks[1] == "pilot":
                    w_char = sm(None, tokens[0], cand_toks[0]).ratio()
                    w_phon = sm(None, q_first_phon, _phonetic_key(cand_toks[0])).ratio()
                    if max(w_char, w_phon) < 0.60:
                        continue
                char_sim = sm(None, clean, cand_key).ratio()
                phon_sim = sm(None, q_phon, cand_phon).ratio()
                score = 0.55 * char_sim + 0.45 * phon_sim
                split_single = False
            elif len(tokens) == 2 and len(cand_toks) == 1 and len(cand_key) >= 6:
                char_sim = sm(None, compact, cand_compact).ratio()
                phon_sim = sm(None, q_phon_compact, cand_phon).ratio()
                score = 0.55 * char_sim + 0.45 * phon_sim
                split_single = True
            else:
                continue

            prev = best_by_phrase.get(cmd.phrase)
            if prev is None or score > prev[0]:
                best_by_phrase[cmd.phrase] = (score, cmd)
                if score > best_score:
                    best_score = score
                    best_cmd = cmd
                    matched_split_single = split_single

        if best_cmd is None:
            return None
        for phrase, (sc, _c) in best_by_phrase.items():
            if phrase != best_cmd.phrase and sc > second_score:
                second_score = sc

        if is_single and not matched_split_single:
            min_score = 0.80 if had_wake else 0.84
            min_margin = 0.06
        else:
            min_score = 0.78 if had_wake else 0.82
            min_margin = 0.05
        if self.verbose:
            print(f"[voice] close '{clean}': {best_cmd.phrase} {best_score:.2f} (2nd {second_score:.2f})")
        if best_score >= min_score and (best_score - second_score) >= min_margin:
            return Resolved(best_cmd.phrase, best_cmd, "close", best_score)
        return None

    def route(self, text: str) -> Optional[Resolved]:
        t = norm_text(text)
        if not t:
            return None
        cmd = self.table.get(t)
        if cmd is not None:
            return self._remember(Resolved(cmd.phrase, cmd, "exact"))
        clean = strip_command_wrappers(t)
        had_wake = clean != t
        joined_clean = _join_prefix_compounds(clean)
        leadin_clean = _strip_asr_leadin(clean)
        joined_leadin = _join_prefix_compounds(leadin_clean)
        seen_cands: set[str] = set()
        exact_cands: list[str] = []
        leadin_only_cands: set[str] = set()
        for cand in (clean, joined_clean, t):
            if cand and cand not in seen_cands:
                seen_cands.add(cand)
                exact_cands.append(cand)
        for cand in (leadin_clean, joined_leadin):
            if cand and cand not in seen_cands:
                seen_cands.add(cand)
                exact_cands.append(cand)
                leadin_only_cands.add(cand)
        for cand in exact_cands:
            cmd = self.table.get(cand)
            if cmd is not None:
                if cand in leadin_only_cands and (
                    cand in _CLOSE_EXCLUDED_PHRASES
                    or cmd.phrase in _CLOSE_EXCLUDED_PHRASES
                    or cmd.builtin == "stop_all"
                ):
                    continue
                return self._remember(Resolved(cmd.phrase, cmd, "exact"))
        best_clean = joined_clean or clean or t
        best_leadin = joined_leadin or leadin_clean
        for cand in exact_cands:
            if cand in leadin_only_cands:
                continue
            combo = parse_combo(cand)
            if combo:
                try:
                    keys = [norm_key(k) for k in combo]
                except ValueError:
                    keys = None
                if keys:
                    label = "+".join(keys)
                    return self._remember(Resolved(label, Command(label, {"keys": label}, [keys], False), "combo"))
            pressed = parse_press_key(cand)
            if pressed:
                try:
                    key = norm_key(pressed)
                except ValueError:
                    key = None
                if key:
                    label = f"press {key}"
                    return self._remember(Resolved(label, Command(label, {"keys": key}, [[key]], False), "key"))
            entry = parse_app_command(cand, self.app_catalog)
            if entry is not None:
                label = f"open {entry.name.lower()}"
                return self._remember(Resolved(label, Command(label, {"app": entry}, [], False), "app"))
            num = parse_click_number(cand)
            if num is not None and cand.split()[0] in ("click", "number"):
                label = f"click {num}"
                return self._remember(Resolved(label, Command(label, {"builtin": "click_number", "arg": num}, [], False), "uia"))
            target = parse_click_element(cand)
            if target is not None:
                label = f"click {target}"
                return self._remember(Resolved(label, Command(label, {"builtin": "click_element", "arg": target}, [], False), "uia"))
        first = best_clean.split()[0] if best_clean else t.split()[0]
        if first in MODIFIER_WORDS or first in ("press", "key", "click", "number"):
            return None
        if self.app_catalog is not None and first in ("open", "launch"):
            return None
        intent = self._parse_natural(best_clean, had_wake=had_wake)
        if intent is not None:
            return self._remember(intent)
        close = self._close_match(best_clean, had_wake=had_wake)
        if close is None and best_leadin != best_clean and best_leadin:
            lead_first = best_leadin.split()[0]
            if (lead_first not in MODIFIER_WORDS
                    and lead_first not in ("press", "key", "click", "number")
                    and not (self.app_catalog is not None and lead_first in ("open", "launch"))):
                close = self._close_match(best_leadin, had_wake=had_wake)
        if close is not None:
            return self._remember(close)
        return self._remember(self.fuzzy(best_clean))

    def fuzzy(self, t: str) -> Optional[Resolved]:
        index = self._index
        if self.embedder is None or index is None:
            return None
        if not 1 <= len(t.split()) <= self.max_words:    # long speech is conversation, not a command
            return None
        try:
            v = self.embedder.embed([t])[0]
        except Exception as e:  # noqa: BLE001
            if not self._warned:
                self._warned = True
                print(f"[voice] embedding call failed: {e}")
            return None
        keys, M, owners = index
        if not keys:
            return None
        sims = M @ v
        order = np.argsort(-sims)
        best = int(order[0])
        second = next((float(sims[j]) for j in order[1:] if owners[j] != owners[best]), -1.0)
        if self.verbose:
            top = ", ".join(f"{keys[j]} {sims[j]:.2f}" for j in order[:3])
            print(f"[voice] fuzzy '{t}': {top}")
        score = float(sims[best])
        cmd = self.table.get(keys[best])
        if cmd is not None and score >= self.min_sim and score - second >= self.margin:
            return Resolved(cmd.phrase, cmd, "fuzzy", score)
        return None


# --------------------------------------------------------------------------- #
# doing things
# --------------------------------------------------------------------------- #
class Actuator:
    """Runs a Command with pyautogui. Builtins are returned to the caller instead."""

    AUTOSCROLL_EVERY = 0.25

    def __init__(self, pg, dry=False, key_delay_ms: float = 0.0, app_catalog: Optional[AppCatalog] = None):
        self.pg, self.dry = pg, dry
        self.key_delay_ms = max(0.0, float(key_delay_ms))
        self.app_catalog = app_catalog
        self.auto = 0
        self._last_auto = 0.0

    def _wheel(self, notches: int, horizontal=False):
        if self.dry or notches == 0:
            return
        try:
            if sys.platform.startswith("win"):
                import ctypes
                mouse_event = ctypes.WinDLL("user32").mouse_event
                mouse_event.argtypes = (ctypes.c_uint, ctypes.c_long, ctypes.c_long,
                                        ctypes.c_int, ctypes.c_size_t)
                mouse_event.restype = None
                flag = 0x1000 if horizontal else 0x0800             # HWHEEL / WHEEL
                step = 120 if notches > 0 else -120
                for _ in range(abs(notches)):
                    mouse_event(flag, 0, 0, step, 0)
                    time.sleep(0.012)
            else:
                (self.pg.hscroll if horizontal else self.pg.scroll)(notches)
        except Exception as e:  # noqa: BLE001
            print(f"[voice] scroll failed: {e}")

    def do(self, cmd: Command) -> Optional[str]:
        a = cmd.action
        if "autoscroll" not in a:                  # any other command stops "keep scrolling"
            self.auto = 0
        if a.get("builtin"):
            if "arg" in a:
                return (a["builtin"], a["arg"])
            return a["builtin"]
        if self.dry:
            printable = {k: (v.name if isinstance(v, AppEntry) else v) for k, v in a.items() if k != "aliases"}
            print(f"[DRY RUN voice] {cmd.phrase}: {json.dumps(printable)}")
        if "autoscroll" in a:
            self.auto = int(a["autoscroll"])
            self._last_auto = 0.0
        if cmd.keys and not self.dry:
            try:
                repeats = max(1, int(a.get("repeat", 1)))
            except (TypeError, ValueError):
                repeats = 1
            delay = max(0.0, float(self.key_delay_ms)) / 1000.0
            first = True
            for _ in range(repeats):
                for combo in cmd.keys:
                    if not first and delay > 0:
                        time.sleep(delay)
                    first = False
                    try:
                        self.pg.hotkey(*combo, interval=0.0)
                    except Exception as e:  # noqa: BLE001
                        print(f"[voice] hotkey failed for {cmd.phrase}: {e}")
        if "text" in a and not self.dry:
            text_val = str(a["text"])
            try:
                type_text(text_val)
            except Exception:  # noqa: BLE001
                try:
                    self.pg.write(text_val, interval=0.005)
                except Exception as e:  # noqa: BLE001
                    print(f"[voice] text input failed for {cmd.phrase}: {e}")
        if "run" in a and not self.dry:
            try:
                raw_args = a.get("args")
                if raw_args is None:
                    args = []
                elif isinstance(raw_args, list):
                    args = [str(x) for x in raw_args]
                else:
                    args = shlex.split(str(raw_args), posix=False)
                subprocess.Popen([str(a["run"])] + args)
            except Exception as e:  # noqa: BLE001
                print(f"[voice] could not run {a['run']}: {e}")
        if "app" in a and not self.dry:
            entry = a["app"]
            if not isinstance(entry, AppEntry):
                entry = (self.app_catalog.resolve(str(entry)) if self.app_catalog is not None
                         else AppEntry(name=str(entry), target=str(entry)))
            if entry is not None:
                try:
                    launch_app(entry)
                except Exception as e:  # noqa: BLE001
                    print(f"[voice] could not open app {entry.name}: {e}")
        if "scroll" in a:
            self._wheel(int(a["scroll"]))
        if "hscroll" in a:
            self._wheel(int(a["hscroll"]), horizontal=True)
        if "mouse" in a and not self.dry:
            kind = a["mouse"]
            try:
                if kind == "double":
                    self.pg.doubleClick()
                elif kind == "triple":
                    self.pg.tripleClick()
                else:
                    self.pg.click(button=kind)
            except Exception as e:  # noqa: BLE001
                print(f"[voice] mouse action failed for {cmd.phrase}: {e}")
        return None

    def tick(self, now: float):
        if self.auto and now - self._last_auto >= self.AUTOSCROLL_EVERY:
            self._last_auto = now
            self._wheel(self.auto)


# --------------------------------------------------------------------------- #
# "talk to the hand": mute audio for a camera-facing palm with fingers spread
# --------------------------------------------------------------------------- #
def ensure_hand_model() -> Path:
    cached_model = cached_data(HAND_MODEL_PATH.name)
    if cached_model.exists() and cached_model.stat().st_size > 1_000_000:
        return cached_model
    APP_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading MediaPipe hand_landmarker.task (~8 MB) ...")
    tmp = HAND_MODEL_PATH.with_suffix(".part")
    try:
        with urllib.request.urlopen(HAND_MODEL_URL, timeout=30) as resp, tmp.open("wb") as out:
            out.write(resp.read())
        tmp.replace(HAND_MODEL_PATH)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return HAND_MODEL_PATH


def is_open_palm(landmarks, world_landmarks, handedness, frame_aspect) -> bool:
    """Require a visible, camera-facing palm and five extended, separated fingers."""
    if len(landmarks) != 21 or len(world_landmarks) != 21 or not handedness:
        return False
    side = handedness[0]
    if side.category_name not in ("Left", "Right") or not side.score >= 0.7:
        return False
    image = np.array([(p.x, p.y) for p in landmarks])
    points = np.array([(p.x, p.y, p.z) for p in world_landmarks])
    if not np.isfinite(points).all() or not np.isfinite(image).all():
        return False
    if (image < 0).any() or (image > 1).any():
        return False

    palm_width = np.linalg.norm(points[5] - points[17])
    normal = np.cross(points[5] - points[0], points[17] - points[0])
    normal_size = np.linalg.norm(normal)
    if palm_width < 1e-6 or normal_size < 1e-8:
        return False
    # MediaPipe's depth grows away from the camera. Its handedness and landmark
    # winding both reverse on a mirrored frame, so the facing test still holds.
    facing = normal[2] * (-1 if side.category_name == "Right" else 1) / normal_size
    if facing < 0.65:
        return False

    for base in (1, 5, 9, 13, 17):
        finger = points[base:base + 4]
        length = np.linalg.norm(np.diff(finger, axis=0), axis=1).sum()
        straightness = 0.85 if base == 1 else 0.9
        if length < 1e-6 or np.linalg.norm(finger[-1] - finger[0]) < straightness * length:
            return False
        # A straight finger folded toward the wrist is not an extended finger.
        if (np.linalg.norm(finger[-1] - points[0]) <
                np.linalg.norm(finger[-2] - points[0]) + 0.1 * palm_width):
            return False

    # Measure the visible finger gaps in the camera image, in equal units on both axes.
    image[:, 0] *= frame_aspect
    visible_palm_width = np.linalg.norm(image[5] - image[17])
    if visible_palm_width < 1e-6:
        return False
    for a, b in ((4, 8), (8, 12), (12, 16), (16, 20)):
        base_a = 2 if a == 4 else a - 3
        base_b = b - 3
        gap = np.linalg.norm(image[a] - image[b])
        base_gap = np.linalg.norm(image[base_a] - image[base_b])
        if gap < max(0.3 * visible_palm_width, 1.25 * base_gap):
            return False
    return True


class HandGate:
    """Mute after `on_checks` open-palm checks; hold for `off_s` after the gesture ends."""

    def __init__(self, landmarker=None, every=3, on_checks=2, off_s=0.7, width=320, lazy: bool = False):
        self.every, self.on_checks, self.off_s, self.width = max(1, every), on_checks, off_s, width
        self._lm_lock = threading.Lock()
        self._closed = False
        self.lm = landmarker if landmarker is not None else (None if lazy else self._make_landmarker())
        self.n = 0
        self.hits = 0
        self.up = False
        self.last_seen = -1e9
        self._ts = 0

    @staticmethod
    def _make_landmarker():
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_hand_model())),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        return vision.HandLandmarker.create_from_options(opts)

    def _detect(self, frame_bgr) -> bool:
        import cv2
        import mediapipe as mp
        with self._lm_lock:
            if self._closed:
                return False
            if self.lm is None:
                self.lm = self._make_landmarker()
            lm = self.lm
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (self.width, max(1, int(h * self.width / w))))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        self._ts += 33 * self.every
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._ts)
        return any(is_open_palm(image, world, side, small.shape[1] / small.shape[0])
                   for image, world, side in
                   zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness))

    def update(self, frame_bgr, t: float, seen: Optional[bool] = None) -> bool:
        self.n += 1
        if seen is not None or self.n % self.every == 0:
            if seen is None:
                seen = self._detect(frame_bgr)
            if seen:
                self.hits += 1
                self.last_seen = t
                if self.hits >= self.on_checks:
                    self.up = True
            else:
                self.hits = 0
        if self.up and t - self.last_seen > self.off_s:
            self.up = False
        return self.up

    def close(self):
        with self._lm_lock:
            self._closed = True
            lm = self.lm
            self.lm = None
        if lm is not None:
            try:
                lm.close()
            except Exception:  # noqa: BLE001
                pass


# --------------------------------------------------------------------------- #
# the listening thread
# --------------------------------------------------------------------------- #
def ensure_vosk_model(path_hint: Optional[str] = None) -> Path:
    if path_hint:
        return Path(path_hint)
    cached_model = cached_data("vosk") / VOSK_MODEL_NAME
    if (cached_model / "am").exists():
        return cached_model
    root = APP_DIR / "vosk"
    model = root / VOSK_MODEL_NAME
    root.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Vosk speech model {VOSK_MODEL_NAME} (~40 MB) ...")
    zpath = root / (VOSK_MODEL_NAME + ".zip.part")
    tmp_dir = Path(tempfile.mkdtemp(dir=root, prefix=f".{VOSK_MODEL_NAME}-"))
    try:
        with urllib.request.urlopen(VOSK_MODEL_URL, timeout=30) as resp, zpath.open("wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp_dir)
        extracted = tmp_dir / VOSK_MODEL_NAME
        if not (extracted / "am").exists():
            raise RuntimeError(f"downloaded Vosk archive missing {VOSK_MODEL_NAME}/am")
        if model.exists():
            shutil.rmtree(model)
        os.replace(extracted, model)
    finally:
        zpath.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return model


MAX_UTT_BLOCKS = 240  # ~15 s cap on buffered utterance audio under continuous noise


class VoiceEngine(threading.Thread):
    """Reads the microphone, decides what was said, and queues ("do", Resolved) for the main loop."""

    def __init__(self, router: Router, out: "queue.Queue", mic=None, min_conf=0.55,
                 model_path=None, verbose=False, whisper_model=DEFAULT_WHISPER_MODEL, dictation_gap=0.75):
        super().__init__(daemon=True, name="voice")
        self.router, self.out, self.mic = router, out, mic
        self.min_conf, self.model_path, self.verbose = min_conf, model_path, verbose
        self._dictation_lock = threading.RLock()
        self._muted = False           # set from the camera loop (open palm)
        self._paused = False          # "pause listener"
        self._status = "STARTING"
        self.error: Optional[str] = None
        self.heard = ("", 0.0)
        self._halt = threading.Event()
        self._dirty_gen = 1
        self._built_gen = 0
        self._pre: list[bytes] = []
        self._utt: list[bytes] = []
        self._in_speech = False
        self._was_muted = False
        self._mic_stall_s = 3.5
        self.whisper_model, self.dictation_gap = whisper_model, dictation_gap
        self.whisper = None
        self._whisper_loading = False
        self._whisper_error: Optional[str] = None
        self._dictation_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dictation")
        self._dictation_buffer = None
        self._live_tracker = None
        self._live_in_flight = False
        self._live_pending = 0
        self._dictation_future = None
        self._dictation_reported = False
        self._dictation_target = None
        self._dictation_generation = 0
        self._was_paused = False
        self._fast_asr = False
        self.rec_cmd = None
        self.rec_paused = None
        self.rec_free = None

    @property
    def muted(self) -> bool:
        with self._dictation_lock:
            return self._muted

    @muted.setter
    def muted(self, value: bool):
        with self._dictation_lock:
            self._muted = bool(value)

    @property
    def paused(self) -> bool:
        with self._dictation_lock:
            return self._paused

    @paused.setter
    def paused(self, value: bool):
        with self._dictation_lock:
            self._paused = bool(value)

    @property
    def status(self) -> str:
        with self._dictation_lock:
            return self._status

    @status.setter
    def status(self, value: str):
        with self._dictation_lock:
            self._status = value

    @property
    def _dirty(self) -> bool:
        with self._dictation_lock:
            return self._dirty_gen != self._built_gen

    @_dirty.setter
    def _dirty(self, value: bool):
        with self._dictation_lock:
            if value:
                self._dirty_gen += 1
            else:
                self._built_gen = self._dirty_gen

    def _idle_status_locked(self) -> str:
        if self._muted:
            return "MUTED (open palm)"
        if self._paused:
            return "PAUSED"
        return "LISTENING"

    # --- public ---------------------------------------------------------- #
    def reload(self):
        with self._dictation_lock:
            self._dirty_gen += 1

    def stop(self):
        self._halt.set()
        self.cancel_dictation()
        self._dictation_pool.shutdown(wait=False, cancel_futures=True)

    def is_dictation_active(self, generation: int) -> bool:
        with self._dictation_lock:
            return (generation == self._dictation_generation and not self._muted
                    and not self._paused and not self._halt.is_set())

    def cancel_dictation(self):
        with self._dictation_lock:
            if self._dictation_buffer is not None or self._dictation_future is not None or self._live_tracker is not None:
                print("[dictation] cancelled; returning to commands", flush=True)
            self._dictation_generation += 1
            self._dictation_buffer = None
            self._live_tracker = None
            self._live_in_flight = False
            self._live_pending = 0
            future, self._dictation_future = self._dictation_future, None
            if future is not None:
                future.cancel()
            self._dirty_gen += 1
            if not self._halt.is_set() and self._status in ("DICTATING", "TRANSCRIBING"):
                self._status = self._idle_status_locked()

    def _capture_dictation_target(self):
        target = foreground_window()
        if target is not None and window_title(target) in ("Pilot", "Pilot - calibration"):
            return None
        return target

    def _inline_dictation_prefix(self, text: str) -> Optional[str]:
        norm = strip_command_wrappers(text)
        if not norm:
            return None
        prefixes = sorted(
            {p for p, c in self.router.table.items() if c.builtin == "dictate"},
            key=len,
            reverse=True,
        )
        for prefix in prefixes:
            if norm.startswith(prefix + " ") and len(norm) > len(prefix) + 1:
                return prefix
        return None

    def _raw_inline_dictation_prefix(self, raw: str, words: list) -> Optional[str]:
        """Detect 'dictate [unk]' or 'dictate ...' directly from grammar command guess."""
        raw_tokens = raw.strip().lower().split()
        if len(raw_tokens) < 2:
            return None
        prefixes = sorted(
            {p for p, c in self.router.table.items() if c.builtin == "dictate"},
            key=len,
            reverse=True,
        )
        for prefix in prefixes:
            p_tokens = prefix.split()
            if len(raw_tokens) > len(p_tokens) and raw_tokens[:len(p_tokens)] == p_tokens:
                # Verify trigger word confidence when Vosk reported per-word scores
                if words:
                    trig_words = [w for w in words[:len(p_tokens)] if w.get("word", "").lower() in p_tokens]
                    if trig_words and any(w.get("conf", 0.0) < self.min_conf for w in trig_words):
                        continue
                return prefix
        return None

    @staticmethod
    def _strip_trigger_prefix(transcript: str, trigger_phrase: str) -> str:
        words = [re.escape(w) for w in trigger_phrase.split() if w]
        if not words:
            return transcript.strip()
        lead = r"(?:(?:hey|ok|okay)\s+)?pilot[\s,.:;\-]+|(?:please|can\s+you|could\s+you|would\s+you|go\s+ahead(?:\s+and)?|just)[\s,.:;\-]+"
        pat = r"^\s*(?:" + lead + r")*" + r"[\s,.:;\-]*".join(words) + r"(?:[\s,.:;\-]+|$)"
        return re.sub(pat, "", transcript, count=1, flags=re.IGNORECASE).strip()

    def _transcribe_inline(self, whisper, audio: bytes, trigger_phrase: str) -> str:
        raw_text = whisper.transcribe(audio)
        return clean_dictation_text(self._strip_trigger_prefix(raw_text, trigger_phrase))

    def submit_inline_dictation(self, audio: bytes, trigger_phrase: str) -> bool:
        with self._dictation_lock:
            if self.whisper is None:
                if self._whisper_loading:
                    print("[dictation] Whisper is still loading; try again in a moment", flush=True)
                    self.heard = ("dictation warming up...", time.time())
                else:
                    print("[dictation] Whisper unavailable; dictation was not started", flush=True)
                    self.heard = ("dictation unavailable", time.time())
                return False
            if self._paused or self._muted or self._halt.is_set() or self._dictation_future is not None:
                return False
            self._dictation_generation += 1
            self._dictation_target = self._capture_dictation_target()
            self._dictation_buffer = None
            self._dictation_reported = False
            self._status = "TRANSCRIBING"
            self.heard = ("TRANSCRIBING inline dictation...", time.time())
            print(f"[dictation] transcribing {len(audio) / (SAMPLE_RATE * 2):.1f}s inline locally", flush=True)
            self._dictation_future = self._dictation_pool.submit(
                self._transcribe_inline, self.whisper, audio, trigger_phrase
            )
            return True

    def begin_dictation(self, initial_text: str = ""):
        initial_clean = clean_dictation_text(initial_text) if initial_text else ""
        queued_chunk = None
        with self._dictation_lock:
            if self.whisper is None:
                if self._whisper_loading:
                    print("[dictation] Whisper is still loading; try again in a moment", flush=True)
                    self.heard = ("dictation warming up...", time.time())
                else:
                    print("[dictation] Whisper unavailable; dictation was not started", flush=True)
                    self.heard = ("dictation unavailable", time.time())
                return
            if self._paused or self._muted or self._halt.is_set():
                return
            self._dictation_generation += 1
            self._dictation_target = self._capture_dictation_target()
            clause_gap = min(max(float(self.dictation_gap), 0.2), 1.5)
            if self._fast_asr:
                # Moonshine decodes quickly, so stream tighter live updates.
                self._dictation_buffer = LiveDictationBuffer(
                    clause_gap=clause_gap, live_min_s=0.45, live_step_s=0.35
                )
            else:
                self._dictation_buffer = LiveDictationBuffer(clause_gap=clause_gap)
            self._live_tracker = LiveAgreementTracker()
            if initial_clean:
                self._dictation_buffer.had_any_speech = True
                self._live_tracker.typed_any = True
                for w in initial_clean.split():
                    self._live_tracker._prev_clause_context.append(w)
                queued_chunk = (initial_clean, self._dictation_target, self._dictation_generation)
            self._live_in_flight = False
            self._dictation_reported = False
            self._status = "DICTATING"
            self.heard = ("LIVE TYPING: speak now ('stop dictating' or pause)", time.time())
        if queued_chunk is not None:
            print(f"[dictation] live: {initial_clean!r}", flush=True)
            self.out.put(("dictation_chunk", queued_chunk))
        if threading.current_thread() is self or not self.is_alive():
            self._reset()
        else:
            self.reload()
        print("[dictation] live typing active: speak now (say 'stop dictating' or pause ~5s to finish)", flush=True)

    def finish_dictation(self, generation: Optional[int] = None):
        with self._dictation_lock:
            if generation is not None and generation != self._dictation_generation:
                return
            self._dictation_buffer = None
            self._live_tracker = None
            self._live_in_flight = False
            self._live_pending = 0
            self._dictation_future = None
            self._dirty_gen += 1
            if not self._halt.is_set():
                self._status = self._idle_status_locked()

    def _load_whisper(self):
        try:
            print(f"[dictation] loading local Whisper {self.whisper_model} ...", flush=True)
            model = LocalWhisper(self.whisper_model)
            with self._dictation_lock:
                self.whisper = model
                self._whisper_loading = False
                self._whisper_error = None
            print("[dictation] ready; say 'dictate' before speaking your text", flush=True)
        except Exception as e:  # noqa: BLE001
            with self._dictation_lock:
                self._whisper_loading = False
                self._whisper_error = str(e)
            print(f"[dictation] unavailable: {e}", flush=True)

    def _run_live_step(self, whisper, tracker, generation: int, target, kind: str, clause_id: int, pcm: bytes):
        try:
            if not self.is_dictation_active(generation):
                return
            if kind == "done":
                msg = ("finished; returning to commands" if tracker.typed_any
                       else "no speech captured; returning to commands")
                print(f"[dictation] {msg}", flush=True)
                self.out.put(("dictation", ("", target, generation)))
                return
            try:
                raw_text = whisper.transcribe(pcm, initial_prompt=tracker.prompt)
            except TypeError:
                raw_text = whisper.transcribe(pcm)
            if not self.is_dictation_active(generation):
                return
            if self._fast_asr and raw_text:
                norm = norm_text(raw_text)
                cmd = self.router.table.get(norm)
                if cmd is not None and cmd.builtin == "stop_all" and len(norm.split()) >= 2:
                    self.cancel_dictation()
                    self._emit(Resolved(cmd.phrase, cmd, "exact"), raw_text)
                    return
            if kind == "live":
                to_type, stopped = tracker.on_live(clause_id, raw_text)
            else:
                to_type, stopped = tracker.on_flush(clause_id, raw_text)
            if to_type:
                print(f"[dictation] live: {to_type!r}", flush=True)
                self.heard = (f'typing: "{to_type.strip()}"', time.time())
                self.out.put(("dictation_chunk", (to_type, target, generation)))
            if stopped:
                with self._dictation_lock:
                    if generation == self._dictation_generation:
                        self._dictation_buffer = None
                print("[dictation] stopped by voice; returning to commands", flush=True)
                self.out.put(("dictation", ("", target, generation)))
        except Exception as e:  # noqa: BLE001
            print(f"[dictation] live transcription failed: {e}", flush=True)
        finally:
            with self._dictation_lock:
                if generation == self._dictation_generation:
                    self._live_pending = max(0, self._live_pending - 1)
                    if kind == "live":
                        self._live_in_flight = False

    def _record_dictation(self, data):
        with self._dictation_lock:
            buffer = self._dictation_buffer
            tracker = self._live_tracker
            generation = self._dictation_generation
            target = self._dictation_target
            whisper = self.whisper
        if buffer is None:
            return
        result = buffer.feed(data)
        if result is None:
            return
        # Streaming LiveDictationBuffer returns a list of (kind, clause_id, pcm) events
        if isinstance(result, list):
            if not result:
                return
            should_reset = False
            for kind, clause_id, pcm in result:
                with self._dictation_lock:
                    if generation != self._dictation_generation or self._halt.is_set():
                        return
                    if whisper is None:
                        self._dictation_buffer = None
                        self._live_tracker = None
                        self._status = self._idle_status_locked()
                        print("[dictation] Whisper unavailable; returning to commands", flush=True)
                        should_reset = True
                        break
                    if kind == "live":
                        if self._live_in_flight:
                            continue
                        self._live_in_flight = True
                    elif kind == "done":
                        self._dictation_buffer = None
                        should_reset = True
                    self._live_pending += 1
                    self._dictation_pool.submit(
                        self._run_live_step, whisper, tracker, generation, target, kind, clause_id, pcm
                    )
            if should_reset:
                self._reset()
            return

        # Legacy single-shot SpeechBuffer path (kept for direct SpeechBuffer compatibility)
        audio = result
        with self._dictation_lock:
            if generation != self._dictation_generation or self._halt.is_set():
                return
            self._dictation_buffer = None
            whisper = self.whisper
            if not audio:
                self._status = self._idle_status_locked()
                print("[dictation] no speech captured; returning to commands", flush=True)
                should_reset = True
            elif whisper is None:
                self._status = self._idle_status_locked()
                print("[dictation] Whisper unavailable; returning to commands", flush=True)
                should_reset = True
            else:
                self._status = "TRANSCRIBING"
                print(f"[dictation] transcribing {len(audio) / (SAMPLE_RATE * 2):.1f}s locally", flush=True)
                self._dictation_future = self._dictation_pool.submit(whisper.transcribe, audio)
                should_reset = True
        if should_reset:
            self._reset()

    def _poll_dictation(self):
        with self._dictation_lock:
            future = self._dictation_future
            if future is None or not future.done() or self._dictation_reported:
                return
            self._dictation_reported = True
            try:
                text = future.result()
            except Exception as e:  # noqa: BLE001
                print(f"[dictation] transcription failed: {e}", flush=True)
                self._dictation_future = None
                self._dirty_gen += 1
                if not self._halt.is_set():
                    self._status = self._idle_status_locked()
                return
            print(f"[dictation] transcript: {text!r}", flush=True)
            self.heard = (text or "<no words recognized>", time.time())
            self.out.put(("dictation", (text, self._dictation_target, self._dictation_generation)))

    # --- internals -------------------------------------------------------- #
    def _grammar(self, only_control=False) -> str:
        if only_control:
            phrases = [p for p, c in self.router.table.items() if c.builtin in ("resume_listener", "stop_all")]
        else:
            phrases = list(self.router.table) + CONTROL_PHRASES + PRESS_KEY_PHRASES + CLICK_NUMBER_PHRASES
            if self.router.app_catalog is not None:
                phrases += self.router.app_catalog.grammar_phrases()
        return json.dumps(sorted(set(phrases)) + ["[unk]"])

    def _build(self, built_gen: Optional[int] = None):
        KR = self._KR
        self.rec_cmd = KR(self.model, SAMPLE_RATE, self._grammar())
        self.rec_paused = KR(self.model, SAMPLE_RATE, self._grammar(only_control=True))
        for r in (self.rec_cmd, self.rec_paused):
            r.SetWords(True)
        self.rec_free = KR(self.model, SAMPLE_RATE)
        with self._dictation_lock:
            if built_gen is None:
                self._built_gen = self._dirty_gen
            else:
                self._built_gen = max(self._built_gen, built_gen)
        self._reset()

    def _reset(self):
        for r in (self.rec_cmd, self.rec_paused):
            if r is None:
                continue
            try:
                r.Reset()
            except Exception:  # noqa: BLE001
                self.reload()
        self._pre, self._utt, self._in_speech = [], [], False

    @staticmethod
    def _refresh_audio_backend(sd):
        try:
            if hasattr(sd, "_terminate") and hasattr(sd, "_initialize"):
                sd._terminate()
                sd._initialize()
        except Exception:  # noqa: BLE001
            pass

    def _mic_loop(self, sd, *, on_open, on_audio, on_before_stream=None):
        """Shared RawInputStream open, idle dictation polling, stall detection, and backoff reconnect loop."""
        mic_backoff = 0.5
        announced_listen = False
        while not self._halt.is_set():
            q: queue.Queue = queue.Queue(maxsize=200)
            last_audio = [time.monotonic()]
            got_audio = [False]

            def callback(indata, frames, t, status):  # noqa: ARG001
                last_audio[0] = time.monotonic()
                got_audio[0] = True
                try:
                    q.put_nowait(bytes(indata))
                except queue.Full:
                    pass

            try:
                t_mic0 = time.perf_counter()
                stream = sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK, device=self.mic,
                                           dtype="int16", channels=1, callback=callback)
                try:
                    dev_name = sd.query_devices(stream.device, "input")["name"]
                except Exception:  # noqa: BLE001
                    dev_name = "default"
                print(f"[startup] mic opened in {(time.perf_counter() - t_mic0) * 1000:.0f}ms: {dev_name} ({SAMPLE_RATE} Hz)", flush=True)
            except Exception as e:  # noqa: BLE001
                self.error = str(e)
                self.status = "RECONNECTING MIC"
                print(f"[voice] microphone unavailable ({e}); retrying in {mic_backoff:.1f}s ...", flush=True)
                self._poll_dictation()
                if self._halt.wait(mic_backoff):
                    break
                mic_backoff = min(mic_backoff * 2.0, 5.0)
                self._refresh_audio_backend(sd)
                continue

            if on_before_stream is not None:
                on_before_stream()
            reconnecting = False
            try:
                with stream:
                    self.error = None
                    if not announced_listen:
                        on_open()
                        announced_listen = True
                    while not self._halt.is_set():
                        try:
                            data = q.get(timeout=0.2)
                        except queue.Empty:
                            try:
                                self._poll_dictation()
                            except Exception as e:  # noqa: BLE001
                                print(f"[voice] error: {e}")
                            active = bool(getattr(stream, "active", True))
                            if not active or (time.monotonic() - last_audio[0]) > self._mic_stall_s:
                                print("[voice] microphone stream lost; reconnecting ...", flush=True)
                                reconnecting = True
                                break
                            continue
                        if got_audio[0]:
                            mic_backoff = 0.5
                        try:
                            on_audio(data)
                        except Exception as e:  # noqa: BLE001
                            print(f"[voice] error: {e}")
            except Exception as e:  # noqa: BLE001
                self.error = str(e)
                print(f"[voice] microphone error: {e}", flush=True)
                reconnecting = True

            if self._halt.is_set():
                break
            if reconnecting:
                self.cancel_dictation()
                self.status = "RECONNECTING MIC"
                if self._halt.wait(mic_backoff):
                    break
                mic_backoff = min(mic_backoff * 2.0, 5.0)
                self._refresh_audio_backend(sd)
        self.status = "OFF"

    def _run_sherpa(self, sd, sherpa_onnx):
        """Fast unified ARM64/x64 loop: Silero VAD (exact pre-roll) + Moonshine-base-en-int8."""
        t_voice0 = time.perf_counter()
        try:
            vad_path = ensure_silero_vad()
            print("[voice] loading native Moonshine base INT8 + Silero VAD ...", flush=True)
            asr = LocalMoonshine(num_threads=4)
            with self._dictation_lock:
                self.whisper = asr
                self._whisper_loading = False
                self._whisper_error = None
                self._fast_asr = True
            vad_cfg = sherpa_onnx.VadModelConfig()
            vad_cfg.silero_vad.model = str(vad_path)
            vad_cfg.silero_vad.threshold = 0.35
            vad_cfg.silero_vad.min_speech_duration = 0.12
            vad_cfg.silero_vad.min_silence_duration = 0.32
            vad_cfg.sample_rate = SAMPLE_RATE
            vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
            print(f"[startup] Moonshine+VAD ready in {(time.perf_counter() - t_voice0) * 1000:.0f}ms (4 CPU threads)", flush=True)
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
            self.status = "OFF"
            print(f"[voice] could not initialize Moonshine speech engine: {e}", flush=True)
            return

        pending_f32 = np.zeros(0, dtype=np.float32)
        # Sample-indexed ring buffer so pre-roll NEVER overlaps vad.front.samples.
        pre_n = int(0.20 * SAMPLE_RATE)
        max_ring = 20 * SAMPLE_RATE
        ring = np.zeros(0, dtype=np.float32)
        ring_start = 0
        was_dictating = False

        def _reset_vad():
            nonlocal pending_f32, ring, ring_start
            vad.reset()
            pending_f32 = np.zeros(0, dtype=np.float32)
            ring = np.zeros(0, dtype=np.float32)
            ring_start = 0

        def _on_before_stream():
            nonlocal was_dictating
            _reset_vad()
            was_dictating = False

        def _on_open():
            print(f"[voice] listening ({len(self.router.table)} phrases, Moonshine base INT8). "
                  f"Say 'pause listener' / 'stop pilot'.")

        def _on_audio(data: bytes):
            nonlocal pending_f32, ring, ring_start, was_dictating
            muted = self.muted
            if muted != self._was_muted:
                self._was_muted = muted
                if muted:
                    self.cancel_dictation()
                _reset_vad()
                was_dictating = False
                print(f"[voice] {'MUTED (open palm)' if muted else 'palm gesture ended; listening resumed'}",
                      flush=True)
            if muted:
                self.status = "MUTED (open palm)"
                return
            paused = self.paused
            if paused != self._was_paused:
                self._was_paused = paused
                if paused:
                    self.cancel_dictation()
                _reset_vad()
                was_dictating = False
            with self._dictation_lock:
                dictating = self._dictation_buffer is not None
            if was_dictating and not dictating:
                _reset_vad()
            was_dictating = dictating
            if dictating:
                self.status = "DICTATING"
                self._record_dictation(data)
                return
            self._poll_dictation()
            with self._dictation_lock:
                busy = self._dictation_future is not None or self._live_pending > 0
            self.status = "PAUSED" if paused else "TRANSCRIBING" if busy else "LISTENING"
            samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            pending_f32 = np.concatenate((pending_f32, samples))
            while pending_f32.size >= 512:
                chunk = pending_f32[:512]
                pending_f32 = pending_f32[512:]
                ring = np.concatenate((ring, chunk))
                if ring.size > max_ring:
                    drop = ring.size - max_ring
                    ring = ring[drop:]
                    ring_start += drop
                vad.accept_waveform(chunk)
            while not vad.empty():
                seg = np.asarray(vad.front.samples, dtype=np.float32)
                seg_start = int(vad.front.start)
                vad.pop()
                if seg.size < 1920:  # < 0.12 s
                    continue
                lead_end = seg_start - ring_start
                lead_beg = max(0, lead_end - pre_n)
                if 0 <= lead_beg < lead_end <= ring.size:
                    seg = np.concatenate((ring[lead_beg:lead_end], seg))
                pcm = (np.clip(seg, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                text = asr.transcribe(pcm)
                if not text:
                    continue
                norm = norm_text(text)
                print(f"[voice] heard: {text!r}", flush=True)
                if paused:
                    clean_norm = strip_command_wrappers(norm)
                    cmd = self.router.table.get(norm) or self.router.table.get(clean_norm)
                    if cmd is not None and cmd.builtin in ("resume_listener", "stop_all"):
                        self._emit(Resolved(cmd.phrase, cmd, "exact"), text)
                    continue
                if busy:
                    clean_norm = strip_command_wrappers(norm)
                    matched_key = norm if norm in self.router.table else (clean_norm if clean_norm in self.router.table else "")
                    cmd = self.router.table.get(matched_key) if matched_key else None
                    if cmd is not None and cmd.builtin == "stop_all" and len(matched_key.split()) >= 2:
                        self.cancel_dictation()
                        self._emit(Resolved(cmd.phrase, cmd, "exact"), text)
                    continue
                trigger = self._inline_dictation_prefix(text)
                if trigger is not None:
                    body = self._strip_trigger_prefix(text, trigger)
                    cleaned, stopped = strip_stop_phrase(body)
                    cleaned = clean_dictation_text(cleaned)
                    if stopped:
                        if cleaned:
                            with self._dictation_lock:
                                self._dictation_generation += 1
                                target = self._capture_dictation_target()
                                gen = self._dictation_generation
                            self.out.put(("dictation", (cleaned, target, gen)))
                    else:
                        self.begin_dictation(initial_text=cleaned)
                        was_dictating = True
                    continue
                r = self.router.route(text)
                if r is not None and r.command.builtin == "resume_listener":
                    r = None
                self._emit(r, text)

        self._mic_loop(sd, on_open=_on_open, on_audio=_on_audio, on_before_stream=_on_before_stream)

    def run(self):
        try:
            import sounddevice as sd
        except Exception as e:  # noqa: BLE001
            self.error = f"missing package ({e}). pip install sounddevice"
            self.status = "OFF"
            print(f"[voice] {self.error}")
            return
        # Prefer unified native Moonshine INT8 + Silero VAD unless Vosk is explicitly selected or mocked.
        if self.model_path is None and "vosk" not in sys.modules:
            try:
                import sherpa_onnx
            except ImportError:
                sherpa_onnx = None
            if sherpa_onnx is not None:
                self._run_sherpa(sd, sherpa_onnx)
                return
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except Exception as e:  # noqa: BLE001
            self.error = f"missing package ({e}). install sherpa-onnx or vosk"
            self.status = "OFF"
            print(f"[voice] {self.error}")
            return
        try:
            SetLogLevel(-1)
            self._KR = KaldiRecognizer
            self.model = Model(str(ensure_vosk_model(self.model_path)))
            self._build()
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
            self.status = "OFF"
            print(f"[voice] could not initialize speech engine: {e}")
            return

        with self._dictation_lock:
            should_load_whisper = self.whisper is None and not self._whisper_loading
            if should_load_whisper:
                self._whisper_loading = True
        if should_load_whisper:
            threading.Thread(target=self._load_whisper, daemon=True, name="whisper-load").start()

        self._mic_loop(
            sd,
            on_open=lambda: print(f"[voice] listening ({len(self.router.table)} phrases). "
                                  f"Say 'pause listener' / 'stop listener'."),
            on_audio=self._step,
        )

    def _step(self, data: bytes):
        with self._dictation_lock:
            target_gen = self._dirty_gen
            need_build = target_gen != self._built_gen
        if need_build:
            self._build(target_gen)
        muted = self.muted
        if muted != self._was_muted:
            self._was_muted = muted
            if muted:
                self.cancel_dictation()
            self._reset()
            print(f"[voice] {'MUTED (open palm)' if muted else 'palm gesture ended; listening resumed'}",
                  flush=True)
        if muted:
            self.status = "MUTED (open palm)"
            return
        paused = self.paused
        if paused != self._was_paused:
            self._was_paused = paused
            if paused:
                self.cancel_dictation()
            self._reset()
        with self._dictation_lock:
            dictating = self._dictation_buffer is not None
        if dictating:
            self.status = "DICTATING"
            # Keep multi-word stop_all phrases available without routing dictated commands.
            if self.rec_paused.AcceptWaveform(data):
                heard = json.loads(self.rec_paused.Result())
                raw = heard.get("text", "")
                norm = norm_text(raw)
                if "[unk]" not in raw and len(norm.split()) >= 2:
                    resolved = self.router.table.get(norm)
                    words = heard.get("result") or []
                    if resolved is not None and resolved.builtin == "stop_all" and words and all(
                            word.get("conf", 0) >= self.min_conf for word in words):
                        self.cancel_dictation()
                        self._emit(Resolved(resolved.phrase, resolved, "exact"), raw)
                        return
            self._record_dictation(data)
            return
        self._poll_dictation()
        with self._dictation_lock:
            busy = self._dictation_future is not None or self._live_pending > 0
        self.status = "PAUSED" if paused else "TRANSCRIBING" if busy else "LISTENING"
        rec = self.rec_paused if paused or busy else self.rec_cmd
        if self._in_speech:
            if len(self._utt) < MAX_UTT_BLOCKS:
                self._utt.append(data)
        else:
            self._pre.append(data)
            if len(self._pre) > 8:                          # keep ~1.0 s of lead-in so leading triggers aren't clipped
                self._pre.pop(0)
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            audio = b"".join(self._utt if self._in_speech else self._pre)
            self._pre, self._utt, self._in_speech = [], [], False
            self._on_utterance(res, audio, paused, busy=busy)
        elif not self._in_speech and json.loads(rec.PartialResult()).get("partial"):
            self._in_speech, self._utt, self._pre = True, list(self._pre), []

    def _transcribe(self, audio: bytes) -> str:
        if len(audio) < 9600:                               # < 0.3 s
            return ""
        try:
            self.rec_free.Reset()
        except Exception:  # noqa: BLE001
            self.rec_free = self._KR(self.model, SAMPLE_RATE)
        parts = []
        if self.rec_free.AcceptWaveform(audio + b"\x00" * 6400):
            parts.append(json.loads(self.rec_free.Result()).get("text", ""))
        parts.append(json.loads(self.rec_free.FinalResult()).get("text", ""))
        return " ".join(p for p in parts if p)

    def _on_utterance(self, res: dict, audio: bytes, paused_rec: bool, busy: bool = False):
        raw = res.get("text", "").strip()
        words = res.get("result") or []
        conf = sum(w.get("conf", 1.0) for w in words) / len(words) if words else 1.0
        confidence = f"{conf:.0%}" if words else "not reported"
        print(f'[voice] command guess: {raw!r} (confidence: {confidence})', flush=True)
        known = "[unk]" not in raw
        norm = norm_text(raw) if known else ""
        cmd = self.router.table.get(norm) if known else None
        combo = parse_combo(raw) if known else None
        pressed = parse_press_key(raw) if known and cmd is None and combo is None else None
        app_entry = (
            parse_app_command(norm, self.router.app_catalog)
            if known and cmd is None and combo is None and pressed is None else None
        )
        if paused_rec:                                      # paused: only resume / 2+-word stop are honoured
            if cmd is not None and conf >= self.min_conf and (
                cmd.builtin == "resume_listener"
                or (cmd.builtin == "stop_all" and len(norm.split()) >= 2)
            ):
                self._emit(Resolved(cmd.phrase, cmd, "exact"), raw)
            else:
                print("[voice] listener paused; ignoring speech", flush=True)
            return
        if busy:                                            # transcribing: only 2+-word stop_all is honoured
            if (cmd is not None and cmd.builtin == "stop_all"
                    and len(norm.split()) >= 2 and conf >= self.min_conf):
                self.cancel_dictation()
                self._emit(Resolved(cmd.phrase, cmd, "exact"), raw)
            else:
                print("[voice] transcribing dictation; ignoring speech", flush=True)
            return
        text = ""
        if self.verbose or (cmd is None and combo is None and pressed is None and app_entry is None) or conf < self.min_conf:
            text = self._transcribe(audio)
            print(f'[voice] transcript: {text!r}' if text else
                  "[voice] transcript: <no words recognized>", flush=True)
        if cmd is not None and conf >= self.min_conf:
            if cmd.builtin == "resume_listener":
                self._emit(None, raw)                       # not paused, nothing to resume
            else:
                self._emit(Resolved(cmd.phrase, cmd, "exact"), raw)
            return
        if combo is not None and conf >= self.min_conf:
            self._emit(self.router.route(raw), raw)
            return
        if pressed is not None and conf >= self.min_conf:
            self._emit(self.router.route(raw), raw)
            return
        if app_entry is not None and conf >= self.min_conf:
            label = f"open {app_entry.name.lower()}"
            self._emit(Resolved(label, Command(label, {"app": app_entry}, [], False), "app"), raw)
            return
        trigger = (self._inline_dictation_prefix(text) if text else None) or self._raw_inline_dictation_prefix(raw, words)
        if trigger is not None:
            self.submit_inline_dictation(audio, trigger)
            return
        r = self.router.route(text) if text else None
        if r is not None and r.command.builtin in ("resume_listener",):
            r = None                                        # not paused, nothing to resume
        self._emit(r, text or raw or "<no words recognized>")

    def _emit(self, r: Optional[Resolved], text: str):
        note = f'"{text}" -> {r.label} ({r.how}{"" if r.how != "fuzzy" else f" {r.score:.2f}"})' \
            if r else f'"{text}" -> no match'
        self.heard = (note, time.time())
        print(f"[voice] {note}", flush=True)
        if r is not None:
            if r.command.builtin == "dictate":
                self.begin_dictation()
            else:
                self.out.put(("do", r))


# --------------------------------------------------------------------------- #
# what pilot.py talks to
# --------------------------------------------------------------------------- #
class VoiceSystem:
    def __init__(self, args, mouse, script_dir: Path):
        self.cfg_path = Path(args.commands) if args.commands else script_dir / "commands.json"
        table, settings, problems = load_commands(self.cfg_path)
        for p in problems:
            print(f"[voice] skipped command {p}")
        embedder = None
        try:
            embedder = make_embedder(args.embed_backend, args.embed_model)
        except Exception as e:  # noqa: BLE001
            print(f"[voice] embedding model unavailable: {e}")
        self.app_catalog = AppCatalog()
        self.router = Router(table, embedder, args.embed_threshold, args.embed_margin,
                             verbose=args.voice_verbose, app_catalog=self.app_catalog)
        self.events: queue.Queue = queue.Queue()
        self._cli_min_conf = args.voice_confidence
        min_conf = self._cli_min_conf if self._cli_min_conf is not None \
            else float(settings.get("minConfidence", 0.55))
        try:
            key_delay_ms = float(settings.get("keyDelayMs", 0.0))
        except (TypeError, ValueError):
            key_delay_ms = 0.0
        self.engine = VoiceEngine(self.router, self.events, args.mic, min_conf,
                                  args.vosk_model, args.voice_verbose, args.whisper_model, args.dictation_gap)
        self.act = Actuator(mouse.pg, dry=args.dry_run, key_delay_ms=key_delay_ms,
                            app_catalog=self.app_catalog)
        self.hand: Optional[HandGate] = None
        self._hand_lock = threading.Lock()
        self._hand_frame = None
        self._hand_ts = 0.0
        self._hand_event = threading.Event()
        self._hand_stop = threading.Event()
        self._hand_thread: Optional[threading.Thread] = None
        if not args.no_hand_mute:
            try:
                self.hand = HandGate(every=args.hand_every, lazy=True)
            except Exception as e:  # noqa: BLE001
                print(f"[voice] hand muting off: {e}")
        self._mtime = self._stat()
        self._next_poll = 0.0
        print(f"[voice] {len(table)} phrases from {self.cfg_path.name}; fuzzy match: "
              f"{embedder if embedder else 'off'}; hand-mute: {'on' if self.hand else 'off'}")

    def _hand_worker(self):
        while not self._hand_stop.is_set():
            if not self._hand_event.wait(timeout=0.2):
                continue
            self._hand_event.clear()
            with self._hand_lock:
                frame, ts = self._hand_frame, self._hand_ts
                self._hand_frame = None
            if frame is None or self.hand is None:
                continue
            try:
                was_muted = self.engine.muted
                muted = self.hand.update(frame, ts)
                self.engine.muted = muted
                if muted and not was_muted:
                    self.engine.cancel_dictation()
                    self.act.auto = 0
            except Exception as e:  # noqa: BLE001
                print(f"[voice] hand muting stopped: {e}")
                self.hand, self.engine.muted = None, False
                return

    def _stat(self):
        try:
            return self.cfg_path.stat().st_mtime
        except OSError:
            return None

    def start(self):
        self.engine.start()
        if self.hand is not None and (self._hand_thread is None or not self._hand_thread.is_alive()):
            self._hand_stop.clear()
            self._hand_thread = threading.Thread(target=self._hand_worker, daemon=True, name="hand-gate")
            self._hand_thread.start()
        self.app_catalog.start_background_refresh(on_updated=self.engine.reload)

    def stop(self):
        self._hand_stop.set()
        self._hand_event.set()
        if self._hand_thread is not None and self._hand_thread.is_alive():
            self._hand_thread.join(timeout=1.5)
        self.engine.stop()
        if self.hand is not None:
            try:
                self.hand.close()
            except Exception:  # noqa: BLE001
                pass

    def clear_events(self):
        self.engine.cancel_dictation()
        while not self.events.empty():
            try:
                self.events.get_nowait()
            except queue.Empty:
                break

    def _poll_config(self, now: float):
        if now < self._next_poll:
            return
        self._next_poll = now + 1.0
        m = self._stat()
        if m is None or m == self._mtime:
            return
        self._mtime = m
        try:
            table, settings, problems = load_commands(self.cfg_path)
        except Exception as e:  # noqa: BLE001
            print(f"[voice] commands.json not reloaded: {e}")
            return
        for p in problems:
            print(f"[voice] skipped command {p}")
        if self._cli_min_conf is None and "minConfidence" in settings:
            try:
                self.engine.min_conf = float(settings["minConfidence"])
            except (TypeError, ValueError):
                pass
        if "keyDelayMs" in settings:
            try:
                self.act.key_delay_ms = max(0.0, float(settings["keyDelayMs"]))
            except (TypeError, ValueError):
                pass
        self.router.set_commands(table)
        self.engine.reload()
        print(f"[voice] reloaded {len(table)} phrases")

    def pump(self, frame, now: float) -> list:
        """Call once per camera frame. Returns pilot-level builtins for pilot.py to handle."""
        if self.hand is not None and frame is not None:
            if self._hand_thread is not None and self._hand_thread.is_alive():
                with self._hand_lock:
                    self._hand_frame = frame
                    self._hand_ts = now
                self._hand_event.set()
            else:
                try:
                    was_muted = self.engine.muted
                    self.engine.muted = self.hand.update(frame, now)
                    if self.engine.muted and not was_muted:
                        self.engine.cancel_dictation()
                        self.act.auto = 0
                except Exception as e:  # noqa: BLE001
                    print(f"[voice] hand muting stopped: {e}")
                    self.hand, self.engine.muted = None, False
        self._poll_config(now)
        out: list[str] = []
        while True:
            try:
                kind, r = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "dictation_chunk":
                text, target, generation = r
                try:
                    if not self.engine.is_dictation_active(generation):
                        print("[dictation] cancelled live chunk was not inserted", flush=True)
                    elif text and not self.act.dry and target is not None and foreground_window() != target:
                        print("[dictation] window changed; stopping live typing", flush=True)
                        self.engine.heard = ("dictation stopped (window changed)", time.time())
                        self.engine.cancel_dictation()
                    elif text:
                        if self.act.dry:
                            print(f"[DRY RUN dictation] would live-type: {text}", flush=True)
                        else:
                            type_text(text)
                            self.engine.heard = (f'typed: "{text.strip()}"', time.time())
                except Exception as e:  # noqa: BLE001
                    print(f"[dictation] could not insert live text: {e}", flush=True)
                continue
            if kind == "dictation":
                text, target, generation = r
                try:
                    if not self.engine.is_dictation_active(generation):
                        print("[dictation] cancelled text was not inserted", flush=True)
                    elif text and not self.act.dry and target is not None and foreground_window() != target:
                        print("[dictation] window changed; text printed above was not inserted", flush=True)
                        self.engine.heard = ("dictation skipped (window changed)", time.time())
                    elif text:
                        if self.act.dry:
                            print(f"[DRY RUN dictation] would type: {text}", flush=True)
                        else:
                            type_text(text)
                            self.engine.heard = (f'typed: "{text}"', time.time())
                            print("[dictation] text inserted; returning to commands", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"[dictation] could not insert text: {e}", flush=True)
                finally:
                    self.engine.finish_dictation(generation)
                continue
            b = self.act.do(r.command)
            if b == "stop_all":
                self.clear_events()
                return [b]
            if b == "pause_listener":
                self.engine.paused = True
                self.engine.cancel_dictation()
                self.act.auto = 0
            elif b == "resume_listener":
                self.engine.paused = False
            elif b:
                if b == "pause_pilot":
                    self.act.auto = 0
                out.append(b)
        if self.engine.muted or self.engine.paused:
            self.act.auto = 0
        self.act.tick(now)
        return out

    def hud_line(self) -> str:
        status = self.engine.status
        if status == "LISTENING" and getattr(self.engine, "_whisper_loading", False):
            status = "LISTENING (loading dictation...)"
        if status == "STARTING" and getattr(self.engine, "_whisper_loading", False):
            status = "LOADING SPEECH..."
        return f"VOICE: {status}" + (f" ({self.engine.error[:40]})" if self.engine.error else "")

    def hud_heard(self) -> str:
        text, t = self.engine.heard
        return text if text and time.time() - t < 3.0 else ""
