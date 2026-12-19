"""Local Windows application discovery and safe voice-command launching."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


@dataclass(frozen=True)
class AppEntry:
    name: str
    target: str
    kind: str = "startfile"  # "startfile" | "exe"


def norm_app_text(text: str) -> str:
    s = str(text).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# Built-in Windows GUI tools and system pages reachable without scanning.
BUILTIN_APPS: dict[str, tuple[str, str, str]] = {
    "notepad": ("Notepad", "notepad.exe", "startfile"),
    "calculator": ("Calculator", "calc.exe", "startfile"),
    "calc": ("Calculator", "calc.exe", "startfile"),
    "paint": ("Paint", "mspaint.exe", "startfile"),
    "mspaint": ("Paint", "mspaint.exe", "startfile"),
    "edge": ("Microsoft Edge", "msedge.exe", "startfile"),
    "microsoft edge": ("Microsoft Edge", "msedge.exe", "startfile"),
    "settings": ("Settings", "ms-settings:", "startfile"),
    "windows settings": ("Settings", "ms-settings:", "startfile"),
    "file explorer": ("File Explorer", "explorer.exe", "startfile"),
    "explorer": ("File Explorer", "explorer.exe", "startfile"),
    "files": ("File Explorer", "explorer.exe", "startfile"),
    "task manager": ("Task Manager", "taskmgr.exe", "startfile"),
    "snipping tool": ("Snipping Tool", "snippingtool.exe", "startfile"),
    "control panel": ("Control Panel", "control.exe", "startfile"),
    "terminal": ("Windows Terminal", "wt.exe", "startfile"),
    "windows terminal": ("Windows Terminal", "wt.exe", "startfile"),
    "command prompt": ("Command Prompt", "cmd.exe", "startfile"),
    "cmd": ("Command Prompt", "cmd.exe", "startfile"),
    "powershell": ("PowerShell", "powershell.exe", "startfile"),
    "clock": ("Clock", "ms-clock:", "startfile"),
    "calendar": ("Calendar", "outlookcal:", "startfile"),
    "photos": ("Photos", "ms-photos:", "startfile"),
    "camera": ("Camera", "microsoft.windows.camera:", "startfile"),
    "store": ("Microsoft Store", "ms-windows-store:", "startfile"),
    "microsoft store": ("Microsoft Store", "ms-windows-store:", "startfile"),
}

# Spoken shorthand -> candidate catalog names / fragments.
APP_ALIASES: dict[str, list[str]] = {
    "chrome": ["google chrome", "chrome"],
    "google chrome": ["google chrome", "chrome"],
    "edge": ["microsoft edge", "edge"],
    "firefox": ["mozilla firefox", "firefox"],
    "brave": ["brave"],
    "vs code": ["visual studio code", "code"],
    "vscode": ["visual studio code", "code"],
    "code": ["visual studio code", "code"],
    "word": ["word", "microsoft word"],
    "excel": ["excel", "microsoft excel"],
    "powerpoint": ["powerpoint", "microsoft powerpoint"],
    "outlook": ["outlook"],
    "teams": ["microsoft teams", "teams"],
    "onenote": ["onenote"],
    "obs": ["obs studio", "obs"],
    "discord": ["discord"],
    "spotify": ["spotify"],
    "slack": ["slack"],
    "zoom": ["zoom workplace", "zoom"],
    "steam": ["steam"],
    "notion": ["notion"],
    "figma": ["figma"],
    "vlc": ["vlc media player", "vlc"],
    "whatsapp": ["whatsapp"],
    "telegram": ["telegram", "telegram desktop"],
    "cursor": ["cursor"],
    "claude": ["claude"],
    "chatgpt": ["chatgpt"],
    "anki": ["anki"],
    "obsidian": ["obsidian"],
    "blender": ["blender"],
    "postman": ["postman"],
}

JUNK_FRAGMENTS = (
    "uninstall",
    "readme",
    "read me",
    "manual",
    "documentation",
    "license",
    "release notes",
    "website",
    "help",
    "check for updates",
    "updater",
    "repair",
    "setup",
    "installer",
    "cross tools",
    "developer command prompt",
    "developer powershell",
    "about ",
    " spy",
    "verifier",
)

STOPWORDS = {
    "it", "this", "that", "there", "here", "up", "down", "in", "out", "on", "off",
    "now", "all", "one", "two", "the", "new", "file", "tab", "window", "page",
    "link", "menu", "something", "anything",
}

GENERIC_SINGLE_WORDS = {
    "app", "apps", "program", "programs", "application", "studio", "manager",
    "viewer", "helper", "player", "desktop", "microsoft", "windows", "google",
}

UNSAFE_EXES = {
    "del", "rm", "erase", "rmdir", "rd", "format", "shutdown", "restart", "logoff",
    "reg", "regedit", "diskpart", "bcdedit", "net", "netsh", "sc", "wmic",
    "taskkill", "tskill", "powershell", "pwsh", "cmd", "cscript", "wscript",
    "mshta", "rundll32", "regsvr32", "msiexec", "certutil", "bitsadmin",
    "schtasks", "cipher", "takeown", "icacls", "attrib",
}


def _is_junk_app_name(name: str) -> bool:
    low = f" {norm_app_text(name)} "
    raw_low = f" {name.lower()} "
    if not low.strip():
        return True
    return any(frag in low or frag in raw_low for frag in JUNK_FRAGMENTS)


def parse_startapps_json(raw_json: str) -> list[tuple[str, str]]:
    """Parse `Get-StartApps | ConvertTo-Json` output into filtered (name, app_id) pairs."""
    if not raw_json or not raw_json.strip():
        return []
    data = json.loads(raw_json)
    items = [data] if isinstance(data, dict) else data if isinstance(data, list) else []
    out: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        app_id = str(item.get("AppID") or "").strip()
        if not name or not app_id or _is_junk_app_name(name):
            continue
        out.append((name, app_id))
    return out


def default_start_menu_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_var in ("APPDATA", "PROGRAMDATA"):
        base = os.environ.get(env_var)
        if base:
            p = Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            if p.is_dir() and p not in dirs:
                dirs.append(p)
    return dirs


class AppCatalog:
    """Thread-safe local catalog of launchable Windows apps + spoken aliases."""

    def __init__(
        self,
        start_menu_dirs: Optional[list[Path]] = None,
        *,
        scan_start_menu: bool = True,
        include_builtins: bool = True,
    ):
        self._lock = threading.Lock()
        self._entries: dict[str, AppEntry] = {}
        self._builtin_keys: set[str] = set()
        if include_builtins:
            for key, (name, target, kind) in BUILTIN_APPS.items():
                self._entries[key] = AppEntry(name=name, target=target, kind=kind)
                self._builtin_keys.add(key)
        if scan_start_menu:
            dirs = default_start_menu_dirs() if start_menu_dirs is None else start_menu_dirs
            self._scan_start_menu(dirs)

    def _scan_start_menu(self, dirs: list[Path]) -> None:
        for root in dirs:
            if not Path(root).is_dir():
                continue
            try:
                entries = list(Path(root).rglob("*"))
            except OSError:
                continue
            for path in entries:
                if path.suffix.lower() not in (".lnk", ".appref-ms"):
                    continue
                if _is_junk_app_name(path.stem):
                    continue
                key = norm_app_text(path.stem)
                if key:
                    with self._lock:
                        self._entries.setdefault(key, AppEntry(name=path.stem, target=str(path), kind="startfile"))

    def add_startapps(self, pairs: list[tuple[str, str]]) -> int:
        added = 0
        with self._lock:
            for name, app_id in pairs:
                key = norm_app_text(name)
                if not key or key in self._entries:
                    continue
                self._entries[key] = AppEntry(
                    name=name,
                    target=f"shell:AppsFolder\\{app_id}",
                    kind="startfile",
                )
                added += 1
        return added

    def start_background_refresh(self, on_updated: Optional[Callable[[], None]] = None) -> Optional[threading.Thread]:
        if not sys.platform.startswith("win"):
            return None

        def _worker():
            ps = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            exe = str(ps) if ps.exists() else "powershell.exe"
            try:
                res = subprocess.run(
                    [exe, "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                     "-Command", "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Get-StartApps | ConvertTo-Json -Compress"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    timeout=25,
                )
                if res.returncode != 0 or not res.stdout.strip():
                    return
                pairs = parse_startapps_json(res.stdout)
                if self.add_startapps(pairs) > 0 and on_updated is not None:
                    on_updated()
            except Exception:  # noqa: BLE001
                pass

        thread = threading.Thread(target=_worker, daemon=True, name="app-catalog")
        thread.start()
        return thread

    def _lookup_locked(self, norm_query: str, *, allow_which: bool = True) -> Optional[AppEntry]:
        if norm_query in self._entries:
            return self._entries[norm_query]

        # Curated spoken alias -> candidate catalog keys / fragments
        for cand in APP_ALIASES.get(norm_query, []):
            if cand in self._entries:
                return self._entries[cand]
            cand_words = cand.split()
            matches = [
                (k, e) for k, e in self._entries.items()
                if all(w in k.split() for w in cand_words)
            ]
            if matches:
                matches.sort(key=lambda pair: (len(pair[0]), pair[0]))
                return matches[0][1]

        # Word-subset / prefix matching against catalog entries
        q_tokens = norm_query.split()
        if len(q_tokens) == 1 and q_tokens[0] in GENERIC_SINGLE_WORDS:
            return None

        candidates: list[tuple[tuple[int, int, int, str], AppEntry]] = []
        for k, entry in self._entries.items():
            k_tokens = k.split()
            if all(t in k_tokens for t in q_tokens):
                starts = 0 if k.startswith(norm_query) else 1
                candidates.append(((0, starts, len(k_tokens), k), entry))
            elif len(norm_query) >= 4 and all(any(kt.startswith(qt) for kt in k_tokens) for qt in q_tokens):
                candidates.append(((1, 0, len(k_tokens), k), entry))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0][1]

        # Fallback: single alphanumeric GUI executable on PATH (excluding unsafe CLI tools)
        if allow_which and len(q_tokens) == 1 and re.fullmatch(r"[a-z0-9]{3,}", norm_query):
            if norm_query not in UNSAFE_EXES:
                found = shutil.which(f"{norm_query}.exe") or shutil.which(norm_query)
                if found:
                    return AppEntry(name=norm_query, target=found, kind="exe")
        return None

    def resolve(self, query: str) -> Optional[AppEntry]:
        q = norm_app_text(query)
        if not q or len(q) < 3 or q in STOPWORDS:
            return None
        with self._lock:
            return self._lookup_locked(q, allow_which=True)

    def grammar_phrases(self, limit: int = 120) -> list[str]:
        phrases: list[str] = []
        seen: set[str] = set()

        def _add(name: str):
            p = f"open {name}"
            if p not in seen and len(phrases) < limit:
                seen.add(p)
                phrases.append(p)

        with self._lock:
            for key in sorted(self._builtin_keys):
                if len(key.split()) <= 2:
                    _add(key)
            for alias in sorted(APP_ALIASES):
                if self._lookup_locked(alias, allow_which=False) is not None:
                    _add(alias)
            installed = sorted(
                (k for k in self._entries if k not in self._builtin_keys and 1 <= len(k.split()) <= 3),
                key=lambda k: (len(k.split()), len(k), k),
            )
            for key in installed:
                _add(key)
                if len(phrases) >= limit:
                    break
        return phrases


def launch_app(entry: AppEntry):
    if entry.kind == "startfile" and hasattr(os, "startfile"):
        os.startfile(entry.target)  # noqa: S606
    else:
        subprocess.Popen([entry.target])
