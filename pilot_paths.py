"""Per-user Pilot data and compatibility with earlier installations."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _default_app_dir():
    local_app_data = os.environ.get("LOCALAPPDATA")
    return Path(local_app_data) / "Pilot" if local_app_data else Path.home() / ".pilot"


APP_DIR = _default_app_dir()
LEGACY_DIR = Path.home() / ".eye_mouse"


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
