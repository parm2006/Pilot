"""Local live-typing Whisper dictation from the same 16 kHz PCM stream as voice commands."""
from collections import deque
from pathlib import Path
import os
import re
import sys
import urllib.request
from typing import Optional

import numpy as np

from pilot_paths import APP_DIR, LEGACY_DIR

SAMPLE_RATE = 16000
FRAME_BYTES = 640  # WebRTC VAD accepts 20 ms of mono int16 audio at 16 kHz.
DEFAULT_WHISPER_MODEL = "base.en"
MOONSHINE_MODEL_NAME = "moonshine-base-en-int8"
MOONSHINE_BASE_URL = "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main"
MOONSHINE_FILES = (
    "preprocess.onnx",
    "encode.int8.onnx",
    "uncached_decode.int8.onnx",
    "cached_decode.int8.onnx",
    "tokens.txt",
)
SILERO_VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"

STOP_DICTATION_PHRASES = (
    "stop dictating",
    "stop dictation",
    "done dictating",
    "finish dictation",
    "finish dictating",
    "end dictation",
    "end dictating",
    "cancel dictation",
)
_STOP_PREFIX_WORDS = frozenset(p.split()[0] for p in STOP_DICTATION_PHRASES)
_STOP_RE = re.compile(
    r"(?:^|[\s,.;:!?-]+)(?:" + "|".join(re.escape(p) for p in STOP_DICTATION_PHRASES) + r")[\s,.;:!?-]*$",
    re.IGNORECASE,
)


def _norm_word(word: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", word.lower())


def agreed_prefix_count(prev_words: list[str], cur_words: list[str]) -> int:
    """Count leading words that agree between two consecutive streaming decodes (LocalAgreement-2)."""
    limit = min(len(prev_words), len(cur_words))
    k = 0
    while k < limit and _norm_word(prev_words[k]) == _norm_word(cur_words[k]):
        k += 1
    return k


def strip_stop_phrase(text: str) -> tuple[str, bool]:
    """Strip a trailing stop-dictation phrase if present -> (cleaned_text, stopped)."""
    cleaned = text.strip()
    if not cleaned:
        return "", False
    m = _STOP_RE.search(cleaned)
    if m is None:
        return cleaned, False
    return cleaned[:m.start()].strip(), True


_FILLER_CORE_RE = re.compile(
    r"(?:^|(?<=[\s,;:(\[-]))(?:um+|uh+|uhm+|erm+|hmm+|hm+|mm+|mhm|uh-huh|ahh+)(?=$|[\s,.;:!?\)\]-])",
    re.IGNORECASE,
)
_FILLER_EDGE_RE = re.compile(
    r"(?:(?<=^)|(?<=,\s)|(?<=,\s\s)|(?<=;\s))\s*(?:er|ah)\s*(?:,\s*|\s+(?=\S)|(?=$|[.!?]))"
    r"|\s*,\s*(?:er|ah)(?=\s*,\s*|\s+[a-z0-9]|$|[.!?])",
    re.IGNORECASE,
)
_FILLER_OH_KEEP = r"(?:my|no|yeah|yes|okay|ok|god|man|boy|well|really|sure|right|wait|hey|look)\b"
_FILLER_OH_RE = re.compile(
    rf"(?:^|(?<=[\s,;:(\[-]))oh(?:,\s*|\s+|$)(?!{_FILLER_OH_KEEP})",
    re.IGNORECASE,
)
_STUTTER_RE = re.compile(
    r"\b(i|the|a|an|to|and|so|but|it|is|we|that|in|on|of|you|for|or)\s+\1\b",
    re.IGNORECASE,
)


def clean_dictation_text(text: str) -> str:
    """Lightly strip vocal fillers and immediate stutters without changing intent."""
    if not text:
        return ""
    raw = text.strip()
    if not raw:
        return ""
    lead_upper = raw[0].isupper()
    s = raw
    # Remove trailing standalone filler "oh" / "um" / etc. cleanly too.
    s = _FILLER_CORE_RE.sub(" ", s)
    s = _FILLER_EDGE_RE.sub(" ", s)
    # Remove filler "oh" unless followed by an idiomatic phrase like "oh no" / "oh yeah".
    s = _FILLER_OH_RE.sub(" ", s)
    # Collapse immediate exact stutters on common function words (e.g. "I I", "the the").
    for _ in range(2):
        s = _STUTTER_RE.sub(r"\1", s)
    # Tidy leftover punctuation and spacing from stripped fillers.
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"(?:,\s*){2,}", ", ", s)
    s = re.sub(r"([,;:])\s*([.!?])", r"\2", s)
    s = re.sub(r"^\s*[,;:]\s*", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    # Clean dangling comma left right before end of string if original didn't intend trailing pause.
    s = re.sub(r",\s*$", "", s).strip()
    if lead_upper and s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def join_live_chunk(words: list[str], already_typed: bool) -> str:
    """Format newly committed words for append-only live typing without double spaces."""
    chunk = " ".join(w for w in words if w).strip()
    if not chunk:
        return ""
    if already_typed and chunk[0] not in ".,!?;:)]}'\"":
        return " " + chunk
    return chunk


def _frame_rms(frame: bytes) -> float:
    arr = np.frombuffer(frame, dtype="<i2")
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))


class _RmsVad:
    """Zero-dependency fallback VAD when neither webrtcvad nor cached Silero ONNX is present."""

    def __init__(self, min_rms: float = 180.0):
        self.min_rms = float(min_rms)

    def is_speech(self, frame: bytes, _sample_rate: int = SAMPLE_RATE) -> bool:
        return _frame_rms(frame) >= self.min_rms


def _make_default_vad() -> tuple[object, bool]:
    """Return (vad, is_webrtc_default). Uses webrtcvad when installed, else Silero ONNX or RMS."""
    try:
        import webrtcvad
        return webrtcvad.Vad(2), True
    except ImportError:
        pass
    for root in (APP_DIR, LEGACY_DIR):
        model = root / "vad" / "silero_vad.onnx"
        if model.exists():
            try:
                return SileroVadAdapter(model), False
            except Exception:  # noqa: BLE001
                pass
    return _RmsVad(), False


def _download_atomic(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=30) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def ensure_silero_vad() -> Path:
    for root in (APP_DIR, LEGACY_DIR):
        cand = root / "vad" / "silero_vad.onnx"
        if cand.exists() and cand.stat().st_size > 100_000:
            return cand
    dest = APP_DIR / "vad" / "silero_vad.onnx"
    print(f"[voice] downloading Silero VAD (~0.6 MB) into {dest} ...", flush=True)
    _download_atomic(SILERO_VAD_URL, dest)
    return dest


def ensure_moonshine_model(model_hint: Optional[str] = None) -> Path:
    if model_hint:
        p = Path(model_hint)
        if p.is_dir():
            return p
    for root in (APP_DIR, LEGACY_DIR):
        cand = root / "moonshine" / MOONSHINE_MODEL_NAME
        if all((cand / name).exists() for name in MOONSHINE_FILES):
            return cand
    dest = APP_DIR / "moonshine" / MOONSHINE_MODEL_NAME
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[voice] downloading Moonshine base INT8 (~274 MB) into {dest} (first run only) ...", flush=True)
    for name in MOONSHINE_FILES:
        target = dest / name
        if not target.exists():
            _download_atomic(f"{MOONSHINE_BASE_URL}/{name}", target)
    return dest


class SileroVadAdapter:
    """Adapts sherpa-onnx Silero VAD (512-sample window) to 20 ms frame .is_speech() calls."""

    _WINDOW = 512

    def __init__(self, model_path: Optional[Path] = None, threshold: float = 0.30):
        import sherpa_onnx
        path = Path(model_path) if model_path is not None else ensure_silero_vad()
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(path)
        cfg.silero_vad.threshold = float(threshold)
        cfg.silero_vad.min_speech_duration = 0.12
        cfg.silero_vad.min_silence_duration = 0.25
        cfg.sample_rate = SAMPLE_RATE
        self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=10)
        self._buf = np.zeros(0, dtype=np.float32)
        self._last = False

    def is_speech(self, frame: bytes, _sample_rate: int = SAMPLE_RATE) -> bool:
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
        if samples.size == 0:
            return False
        self._buf = np.concatenate((self._buf, samples))
        while self._buf.size >= self._WINDOW:
            self._vad.accept_waveform(self._buf[:self._WINDOW])
            self._buf = self._buf[self._WINDOW:]
            self._last = bool(self._vad.is_speech_detected())
            while not self._vad.empty():
                self._vad.pop()
        return self._last


class LocalMoonshine:
    """Fast native ARM64/x64 Moonshine-base-en-int8 ASR via sherpa-onnx (4 CPU threads)."""

    def __init__(self, model_dir: Optional[str] = None, num_threads: int = 4):
        import sherpa_onnx
        mdir = ensure_moonshine_model(model_dir)
        self.model_dir = mdir
        self.rec = sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(mdir / "preprocess.onnx"),
            encoder=str(mdir / "encode.int8.onnx"),
            uncached_decoder=str(mdir / "uncached_decode.int8.onnx"),
            cached_decoder=str(mdir / "cached_decode.int8.onnx"),
            tokens=str(mdir / "tokens.txt"),
            num_threads=max(1, int(num_threads)),
            provider="cpu",
        )

    def transcribe(self, pcm: bytes, *, initial_prompt: Optional[str] = None) -> str:  # noqa: ARG002
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if audio.size < 1600:  # < 0.1 s
            return ""
        audio = audio - float(audio.mean())
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio * audio)))
        if peak < 0.006 or rms < 0.002:
            return ""
        if peak < 0.5 and rms >= 0.005:
            audio = audio * min(0.8 / peak, 4.0)
        stream = self.rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio)
        self.rec.decode_stream(stream)
        return stream.result.text.strip()


class SpeechBuffer:
    """Capture one phrase, finishing after a pause or returning b'' after no speech."""

    def __init__(self, gap=0.8, vad=None, min_rms: float = 0.0):
        if not 0.2 <= gap <= 5.0:
            raise ValueError("dictation gap must be between 0.2 and 5 seconds")
        if vad is None:
            vad, is_webrtc = _make_default_vad()
            self._real_vad = vad
            if min_rms == 0.0 and is_webrtc:
                min_rms = 80.0
        else:
            self._real_vad = None
        self.vad = vad
        self.min_rms = float(min_rms)
        self.gap_frames = round(gap / 0.02)
        self.pending = b""
        self.lead = deque(maxlen=25)
        self.frames = []
        self.speech_frames = 0
        self.silent_frames = 0
        self.total_frames = 0

    def _is_speech(self, frame: bytes) -> bool:
        if self.min_rms > 0.0 and (self._real_vad is None or self.vad is self._real_vad):
            if _frame_rms(frame) < self.min_rms:
                return False
        return bool(self.vad.is_speech(frame, SAMPLE_RATE))

    def feed(self, data):
        self.pending += data
        while len(self.pending) >= FRAME_BYTES:
            frame, self.pending = self.pending[:FRAME_BYTES], self.pending[FRAME_BYTES:]
            speech = self._is_speech(frame)
            self.total_frames += 1
            if speech:
                if not self.frames:
                    self.frames.extend(self.lead)
                    self.lead.clear()
                self.frames.append(frame)
                self.speech_frames += 1
                self.silent_frames = 0
            elif self.frames:
                self.frames.append(frame)
                self.silent_frames += 1
            else:
                self.lead.append(frame)
            if self.frames and self.silent_frames >= self.gap_frames:
                return b"".join(self.frames) if self.speech_frames >= 4 else b""
            if not self.frames and self.total_frames >= 500:  # ten seconds to begin speaking
                return b""
            if len(self.frames) >= 3000:
                return b"".join(self.frames)
        return None


class LiveDictationBuffer:
    """Continuous streaming dictation buffer supporting live partial snapshots and clause flushes.

    Feeds 20 ms VAD frames without dropping audio while Whisper decodes in the background.
    """

    def __init__(
        self,
        clause_gap: float = 0.75,
        idle_exit: float = 5.5,
        start_timeout: float = 10.0,
        live_min_s: float = 0.70,
        live_step_s: float = 0.65,
        max_clause_s: float = 14.0,
        vad=None,
        min_rms: float = 0.0,
    ):
        if not 0.2 <= clause_gap <= 5.0:
            raise ValueError("dictation gap must be between 0.2 and 5 seconds")
        if vad is None:
            vad, is_webrtc = _make_default_vad()
            self._real_vad = vad
            if min_rms == 0.0 and is_webrtc:
                min_rms = 80.0
        else:
            self._real_vad = None
        self.vad = vad
        self.min_rms = float(min_rms)
        self.clause_gap_frames = max(10, round(clause_gap / 0.02))
        self.idle_exit_frames = max(self.clause_gap_frames + 20, round(idle_exit / 0.02))
        self.start_timeout_frames = max(50, round(start_timeout / 0.02))
        self.live_min_frames = max(15, round(live_min_s / 0.02))
        self.live_step_frames = max(10, round(live_step_s / 0.02))
        self.max_clause_frames = max(100, round(max_clause_s / 0.02))

        self.pending = b""
        self.lead: deque[bytes] = deque(maxlen=25)
        self.frames: list[bytes] = []
        self.speech_frames = 0
        self.silent_frames = 0
        self.idle_frames = 0
        self.had_any_speech = False
        self.clause_id = 0
        self._last_live_len = 0

    def _is_speech(self, frame: bytes) -> bool:
        if self.min_rms > 0.0 and (self._real_vad is None or self.vad is self._real_vad):
            if _frame_rms(frame) < self.min_rms:
                return False
        return bool(self.vad.is_speech(frame, SAMPLE_RATE))

    def _reset_clause(self):
        self.frames = []
        self.speech_frames = 0
        self.silent_frames = 0
        self._last_live_len = 0
        self.clause_id += 1

    def feed(self, data: bytes) -> list[tuple[str, int, bytes]]:
        """Ingest PCM audio and return zero or more actions:
        - ("live", clause_id, pcm): snapshot for incremental live typing while still speaking
        - ("flush", clause_id, pcm): finished clause/sentence to commit completely
        - ("done", clause_id, b""): prolonged silence -> exit live dictation back to commands
        """
        events: list[tuple[str, int, bytes]] = []
        self.pending += data
        while len(self.pending) >= FRAME_BYTES:
            frame, self.pending = self.pending[:FRAME_BYTES], self.pending[FRAME_BYTES:]
            speech = self._is_speech(frame)
            if speech:
                if not self.frames:
                    self.frames.extend(self.lead)
                    self.lead.clear()
                self.frames.append(frame)
                self.speech_frames += 1
                self.silent_frames = 0
                self.idle_frames = 0
                if self.speech_frames >= 4:
                    self.had_any_speech = True
            elif self.frames:
                self.frames.append(frame)
                self.silent_frames += 1
                self.idle_frames += 1
            else:
                self.lead.append(frame)
                self.idle_frames += 1

            # 1) End of clause on brief pause (or hard length cap)
            if self.frames:
                hit_pause = self.silent_frames >= self.clause_gap_frames
                hit_soft_cap = len(self.frames) >= int(self.max_clause_frames * 0.72) and self.silent_frames >= 7
                hit_hard_cap = len(self.frames) >= self.max_clause_frames
                if hit_pause or hit_soft_cap or hit_hard_cap:
                    if self.speech_frames >= 4:
                        events.append(("flush", self.clause_id, b"".join(self.frames)))
                    self._reset_clause()
                    continue

                # 2) Periodic live snapshot while actively speaking (never right before a pause flush)
                if (self.silent_frames <= 3
                        and self.speech_frames >= 8
                        and len(self.frames) >= self.live_min_frames
                        and len(self.frames) - self._last_live_len >= self.live_step_frames):
                    self._last_live_len = len(self.frames)
                    events.append(("live", self.clause_id, b"".join(self.frames)))
                    continue

            # 3) Prolonged silence -> auto-exit live dictation mode cleanly
            timeout = self.idle_exit_frames if self.had_any_speech else self.start_timeout_frames
            if not self.frames and self.idle_frames >= timeout:
                events.append(("done", self.clause_id, b""))
                self.idle_frames = 0
                break
        return events


class LiveAgreementTracker:
    """Tracks committed words across streaming Whisper passes for append-only live typing."""

    def __init__(self):
        self.clause_id = -1
        self.prev_words: list[str] = []
        self.committed: list[str] = []
        self.typed_any = False
        self._clause_words: list[str] = []
        self._prev_clause_context: deque[str] = deque(maxlen=18)

    @property
    def prompt(self) -> Optional[str]:
        """Context from completed earlier clauses only (never from the in-progress clause)."""
        return " ".join(self._prev_clause_context) if self._prev_clause_context else None

    def _begin_clause(self, clause_id: int):
        if clause_id != self.clause_id:
            if self._clause_words:
                for w in self._clause_words:
                    self._prev_clause_context.append(w)
                self._clause_words = []
            self.clause_id = clause_id
            self.prev_words = []
            self.committed = []

    def _aligned_offset(self, cur_words: list[str]) -> int:
        """Locate where uncommitted words begin in cur_words, resilient to contraction merges."""
        n_com = len(self.committed)
        if n_com == 0:
            return 0
        norm_com = [_norm_word(w) for w in self.committed]
        norm_cur = [_norm_word(w) for w in cur_words]
        # Exact prefix match (the common case)
        if len(norm_cur) >= n_com and norm_cur[:n_com] == norm_com:
            return n_com
        # Look for the last 2 (or 1) committed words near n_com in case a contraction shifted count
        for tail_len in (3, 2, 1):
            if n_com < tail_len:
                continue
            tail = norm_com[-tail_len:]
            lo = max(0, n_com - tail_len - 2)
            hi = min(len(norm_cur) - tail_len, n_com - tail_len + 2)
            for start in range(lo, hi + 1):
                if norm_cur[start:start + tail_len] == tail:
                    return start + tail_len
        return min(n_com, len(cur_words))

    def _holdback_for_stop_phrase(self, words: list[str]) -> int:
        """Hold back 1-2 trailing words if they could be the start of 'stop dictating'."""
        if not words:
            return 0
        tail1 = _norm_word(words[-1])
        tail2 = _norm_word(words[-2]) if len(words) >= 2 else ""
        if tail2 in _STOP_PREFIX_WORDS:
            return 2
        if tail1 in _STOP_PREFIX_WORDS:
            return 1
        return 1

    def on_live(self, clause_id: int, text: str) -> tuple[str, bool]:
        """Process an incremental live decode -> (text_to_type_now, stop_requested)."""
        self._begin_clause(clause_id)
        cleaned, stopped = strip_stop_phrase(text)
        cleaned = clean_dictation_text(cleaned)
        cur_words = cleaned.split()
        offset = self._aligned_offset(cur_words)
        if stopped:
            new_words = cur_words[offset:]
            self.committed.extend(new_words)
            self.prev_words = cur_words
            return self._emit(new_words), True

        agreed = agreed_prefix_count(self.prev_words, cur_words)
        margin = self._holdback_for_stop_phrase(cur_words)
        safe_commit = min(agreed, max(0, len(cur_words) - margin))
        self.prev_words = cur_words
        if safe_commit > offset:
            new_words = cur_words[offset:safe_commit]
            self.committed.extend(new_words)
            return self._emit(new_words), False
        return "", False

    def on_flush(self, clause_id: int, text: str) -> tuple[str, bool]:
        """Process final decode of a completed clause -> (remaining_text_to_type, stop_requested)."""
        self._begin_clause(clause_id)
        cleaned, stopped = strip_stop_phrase(text)
        cleaned = clean_dictation_text(cleaned)
        cur_words = cleaned.split()
        offset = self._aligned_offset(cur_words)
        new_words = cur_words[offset:]
        self.committed.extend(new_words)
        self.prev_words = []
        out = self._emit(new_words)
        # Promote completed clause words into context for the next clause
        for w in self._clause_words:
            self._prev_clause_context.append(w)
        self._clause_words = []
        return out, stopped

    def _emit(self, words: list[str]) -> str:
        out = join_live_chunk(words, self.typed_any)
        if out:
            self.typed_any = True
            self._clause_words.extend(words)
        return out


def ensure_whisper_model(model_name: str = DEFAULT_WHISPER_MODEL) -> str:
    """Return a local path to the requested Whisper model, downloading into APP_DIR on cache miss."""
    if Path(model_name).is_dir():
        return str(Path(model_name))
    from faster_whisper.utils import download_model

    cache_dirs: list[Path] = []
    for directory in (APP_DIR / "whisper", LEGACY_DIR / "whisper"):
        if directory not in cache_dirs:
            cache_dirs.append(directory)

    for directory in cache_dirs:
        if not directory.exists():
            continue
        try:
            return download_model(model_name, cache_dir=str(directory), local_files_only=True)
        except ValueError:
            raise
        except OSError:
            continue
        except Exception as e:  # noqa: BLE001
            if "LocalEntryNotFound" in type(e).__name__ or "NotFound" in type(e).__name__:
                continue
            raise

    target = APP_DIR / "whisper"
    target.mkdir(parents=True, exist_ok=True)
    print(f"[dictation] downloading Whisper '{model_name}' into {target} (first run only) ...",
          flush=True)
    try:
        return download_model(model_name, cache_dir=str(target), local_files_only=False)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"could not download Whisper model '{model_name}' into {target}: {e}. "
            f"Check your network connection or pass --whisper-model <local_path>."
        ) from e


class LocalWhisper:
    def __init__(self, model_name=DEFAULT_WHISPER_MODEL):
        from faster_whisper import WhisperModel
        resolved = ensure_whisper_model(model_name)
        cpu_threads = min(8, os.cpu_count() or 4)
        self.model = WhisperModel(resolved, device="cpu", compute_type="int8",
                                  cpu_threads=cpu_threads, local_files_only=True)

    def transcribe(self, pcm, *, initial_prompt: Optional[str] = None):
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if audio.size == 0:
            return ""
        audio -= audio.mean()
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio * audio)))
        if peak < 0.006 or rms < 0.002:
            return ""
        if peak < 0.5 and rms >= 0.005:
            audio *= min(0.8 / peak, 4.0)
        kwargs = {
            "language": "en",
            "beam_size": 1,
            "best_of": 1,
            "temperature": 0.0,
            "without_timestamps": True,
            "no_speech_threshold": 0.6,
            "condition_on_previous_text": False,
            "vad_filter": False,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        segments, _ = self.model.transcribe(audio, **kwargs)
        out = []
        for s in segments:
            if getattr(s, "no_speech_prob", 0.0) > 0.65:
                continue
            if getattr(s, "avg_logprob", 0.0) < -1.15:
                continue
            txt = s.text.strip()
            if txt:
                out.append(txt)
        return " ".join(out)


def foreground_window():
    if not sys.platform.startswith("win"):
        return None
    import ctypes
    get_window = ctypes.windll.user32.GetForegroundWindow
    get_window.restype = ctypes.c_void_p
    return get_window()


def window_title(hwnd) -> str:
    if not hwnd or not sys.platform.startswith("win"):
        return ""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        handle = ctypes.c_void_p(hwnd)
        length = int(user32.GetWindowTextLengthW(handle))
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(handle, buf, length + 1)
        return buf.value
    except Exception:  # noqa: BLE001
        return ""


def type_text(text):
    # pynput uses Windows Unicode input for characters outside the keyboard layout.
    from pynput.keyboard import Controller
    Controller().type(text)
