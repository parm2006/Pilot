"""Desktop entry point used by the Windows shortcut."""

from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import tkinter as tk
from tkinter import messagebox

from pilot_paths import APP_DIR, migrate_settings
from pilot_setup import Preferences, show_setup
from pilot_startup import (
    DESKTOP_LOCK,
    configure_wake,
    session_lock,
    stop_wake_listener,
    wait_for_wake_microphone,
    wake_enabled,
    wake_registered_command,
    wake_startup_command,
)

SETUP_PATH = APP_DIR / "setup.json"


@contextmanager
def hidden_tk_parent():
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()


def read_preferences():
    try:
        data = json.loads(SETUP_PATH.read_text(encoding="utf-8"))
        return Preferences(**data["preferences"])
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None


def save_preferences(preferences):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=APP_DIR, delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        temporary_path.write_text(json.dumps({
            "preferences": vars(preferences),
            "launch_flags": preferences.launch_flags(),
        }, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(SETUP_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    stdout, stderr = sys.stdout, sys.stderr
    argv = sys.argv[1:]
    silent = argv in (["--disable-wake"], ["--stop-wake"], ["--sync-wake"])
    try:
        with open(os.devnull, "w", encoding="utf-8") as quiet:
            sys.stdout = stdout or quiet
            sys.stderr = stderr or quiet
            try:
                migrate_settings()
                if argv == ["--disable-wake"]:
                    change_wake_setting(False)
                elif argv == ["--stop-wake"]:
                    stop_wake_listener()
                elif argv == ["--sync-wake"]:
                    sync_wake_listener()
                elif argv == ["--wake-settings"]:
                    show_wake_settings()
                else:
                    with session_lock(DESKTOP_LOCK, timeout_ms=250) as acquired:
                        if acquired:
                            wait_for_wake_microphone()
                            launch_desktop(start_paused="--start-paused" in argv)
            finally:
                sys.stdout, sys.stderr = stdout, stderr
    except SystemExit as error:
        if error.code in (None, 0) or silent:
            return
        with hidden_tk_parent() as parent:
            messagebox.showerror("Pilot", str(error) or "Pilot could not start.", parent=parent)
    except Exception as error:
        if silent:
            return
        with hidden_tk_parent() as parent:
            messagebox.showerror("Pilot", str(error) or "Pilot could not start.", parent=parent)


def change_wake_setting(enabled):
    configure_wake(enabled)
    saved = read_preferences()
    if saved is not None:
        save_preferences(replace(saved, startup_listener=enabled))


def show_wake_settings():
    state = "on" if wake_enabled() else "off"
    with hidden_tk_parent() as parent:
        enabled = messagebox.askyesnocancel(
            "Pilot Wake Listener",
            f"Starting the wake listener with Windows is currently {state}.\n\n"
            "Start it automatically when you log into Windows?\n"
            "Say “Pilot” to open the app while it’s listening.",
            parent=parent,
        )
    if enabled is not None:
        change_wake_setting(enabled)


def refresh_wake_registration():
    if wake_registered_command() == wake_startup_command():
        return
    try:
        configure_wake(True)
    except (OSError, RuntimeError) as error:
        with hidden_tk_parent() as parent:
            messagebox.showwarning("Pilot Wake Listener", str(error), parent=parent)


def sync_wake_listener():
    saved = read_preferences()
    should_enable = (saved.startup_listener if saved is not None else False) or wake_enabled()
    if should_enable:
        try:
            configure_wake(True)
        except (OSError, RuntimeError):
            pass


def launch_desktop(*, start_paused=False):
    session_flags = ["--start-paused"] if start_paused else []
    saved = read_preferences()
    if saved is not None:
        if saved.startup_listener:
            refresh_wake_registration()
        from pilot import parse_args, run

        run(parse_args([*saved.launch_flags(), *session_flags]))
        return

    preferences = Preferences(startup_listener=wake_enabled())
    error_message = ""
    while True:
        preferences = show_setup(preferences, error_message)
        if preferences is None:
            return

        from pilot import parse_args, run

        completed = False

        def finish_setup():
            nonlocal completed
            try:
                configure_wake(preferences.startup_listener)
            except (OSError, RuntimeError) as error:
                with hidden_tk_parent() as parent:
                    messagebox.showwarning("Pilot Wake Listener", str(error), parent=parent)
                save_preferences(replace(preferences, startup_listener=wake_enabled()))
            else:
                save_preferences(preferences)
            completed = True

        try:
            flags = [*preferences.launch_flags(), *session_flags, "--recalibrate"]
            run(parse_args(flags), on_calibrated=finish_setup)
        except (RuntimeError, SystemExit, OSError) as error:
            if completed:
                raise
            error_message = str(error)
        else:
            if completed:
                return
            error_message = "Calibration was canceled. Start again when you’re ready."


if __name__ == "__main__":
    main()
