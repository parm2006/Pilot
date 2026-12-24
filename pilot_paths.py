"""Per-user Pilot data and compatibility with earlier installations."""

from contextlib import contextmanager
from datetime import datetime
import io
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import threading


def _default_app_dir():
    local_app_data = os.environ.get("LOCALAPPDATA")
    return Path(local_app_data) / "Pilot" if local_app_data else Path.home() / ".pilot"


APP_DIR = _default_app_dir()
LEGACY_DIR = Path.home() / ".eye_mouse"
LOG_PATH = APP_DIR / "pilot.log"
_MAX_LOG_BYTES = 512 * 1024
_ACTIVE_LOG = threading.local()


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


class _TeeLog(io.TextIOBase):
    """Mirror stdout/stderr to both the original console (if any) and Pilot's log file."""

    def __init__(self, stream, file_handle, lock):
        self.stream = stream
        self.file = file_handle
        self.lock = lock
        self._buf = ""

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", None) or "utf-8"

    @property
    def errors(self):
        return getattr(self.stream, "errors", None) or "replace"

    def writable(self):
        return True

    def isatty(self):
        return bool(self.stream is not None and hasattr(self.stream, "isatty") and self.stream.isatty())

    def write(self, text):
        if not text:
            return 0
        with self.lock:
            if self.stream is not None:
                try:
                    self.stream.write(text)
                    self.stream.flush()
                except OSError:
                    pass
            self._buf += text
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                stamp = _timestamp()
                self.file.write(f"[{stamp}] {line}\n")
            self.file.flush()
        return len(text)

    def flush(self):
        with self.lock:
            if self.stream is not None:
                try:
                    self.stream.flush()
                except OSError:
                    pass
            if self._buf:
                stamp = _timestamp()
                self.file.write(f"[{stamp}] {self._buf}\n")
                self._buf = ""
            self.file.flush()


@contextmanager
def session_log(header: str = "", log_path: Path | None = None):
    """Tee stdout and stderr to a size-capped timestamped log file (no-op if already active)."""
    if getattr(_ACTIVE_LOG, "active", False):
        yield log_path or LOG_PATH
        return
    target = Path(log_path) if log_path is not None else LOG_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > _MAX_LOG_BYTES:
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()[-400:]
            target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        fh = target.open("a", encoding="utf-8", errors="replace")
    except OSError:
        yield target
        return

    orig_out, orig_err = sys.stdout, sys.stderr
    lock = threading.Lock()
    out_tee = _TeeLog(orig_out, fh, lock)
    err_tee = _TeeLog(orig_err, fh, lock)
    _ACTIVE_LOG.active = True
    try:
        stamp = _timestamp()
        note = f" ({header})" if header else ""
        fh.write(f"[{stamp}] === Pilot session started{note} ===\n")
        fh.flush()
        sys.stdout = out_tee
        sys.stderr = err_tee
        if header:
            print(f"[log] session log: {target}", flush=True)
        yield target
    finally:
        try:
            out_tee.flush()
            err_tee.flush()
        except OSError:
            pass
        sys.stdout, sys.stderr = orig_out, orig_err
        _ACTIVE_LOG.active = False
        try:
            stamp = _timestamp()
            fh.write(f"[{stamp}] === Pilot session ended ===\n")
            fh.close()
        except OSError:
            pass


def icon_path() -> Path | None:
    here = Path(__file__).resolve().parent
    for candidate in (here / "pilot.ico", here / "packaging" / "pilot.ico"):
        if candidate.exists():
            return candidate
    return None


def logo_path() -> Path | None:
    here = Path(__file__).resolve().parent
    for candidate in (here / "pilot-logo.png", here / "assets" / "pilot-logo.png"):
        if candidate.exists():
            return candidate
    return None


def cached_data(name):
    path = APP_DIR / name
    legacy = LEGACY_DIR / name
    return legacy if not path.exists() and legacy.exists() else path


def migrate_settings():
    # Keep the old files available to earlier builds and avoid copying large models.
    for name in ("setup.json", "profile.json"):
        legacy, current = LEGACY_DIR / name, APP_DIR / name
        if not legacy.is_file() or current.exists():
            continue
        temporary_path = None
        try:
            contents = legacy.read_bytes()
            APP_DIR.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="wb", dir=APP_DIR, delete=False) as stream:
                temporary_path = Path(stream.name)
                stream.write(contents)
            if not current.exists():
                temporary_path.replace(current)
                temporary_path = None
        except OSError:
            pass
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
