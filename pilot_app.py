"""Desktop entry point used by the Windows shortcut."""

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import threading
import time
import tkinter as tk
from tkinter import messagebox
import traceback

from pilot_paths import APP_DIR, migrate_settings, session_log
from pilot_setup import Preferences, apply_window_icon, show_setup
from pilot_startup import (
    DESKTOP_LOCK,
    configure_wake,
    session_lock,
    signal_startup_ready,
    stop_wake_listener,
    wait_for_wake_microphone,
    wake_enabled,
    wake_registered_command,
    wake_running,
    wake_startup_command,
)

SETUP_PATH = APP_DIR / "setup.json"


@contextmanager
def hidden_tk_parent():
    root = tk.Tk()
    apply_window_icon(root)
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


def _enable_dpi_awareness():
    if sys.platform != "win32":
        return
    try:
        import ctypes
        user32 = ctypes.windll.user32
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
        elif hasattr(user32, "SetProcessDPIAware"):
            user32.SetProcessDPIAware()
    except Exception:  # noqa: BLE001
        pass


def _set_app_user_model_id():
    if sys.platform != "win32":
        return
    try:
        import ctypes
        shell32 = ctypes.WinDLL("shell32")
        shell32.SetCurrentProcessExplicitAppUserModelID("Pilot.Desktop")
    except Exception:  # noqa: BLE001
        pass


def main():
    t0 = time.perf_counter()
    _enable_dpi_awareness()
    _set_app_user_model_id()
    argv = sys.argv[1:]
    from_wake = "--from-wake" in argv
    silent = argv in (["--disable-wake"], ["--stop-wake"], ["--sync-wake"], ["--wake-settings"])
    try:
        with session_log(f"pilot_app argv={argv}"):
            try:
                migrate_settings()
                if argv == ["--disable-wake"]:
                    change_wake_setting(False)
                elif argv == ["--stop-wake"]:
                    stop_wake_listener()
                elif argv in (["--sync-wake"], ["--wake-settings"]):
                    sync_wake_listener()
                else:
                    with session_lock(DESKTOP_LOCK, timeout_ms=250) as acquired:
                        if acquired:
                            print(f"[startup] lock_acquired in {(time.perf_counter() - t0) * 1000:.0f}ms", flush=True)
                            ring = None
                            if not from_wake:
                                from pilot_ring import CursorRing

                                ring = CursorRing()
                                ring.start()
                            try:
                                t_mic = time.perf_counter()
                                wait_for_wake_microphone()
                                print(f"[startup] wake_mic_wait took {(time.perf_counter() - t_mic) * 1000:.0f}ms", flush=True)
                                launch_desktop(
                                    start_paused="--start-paused" in argv,
                                    show_preview=("--preview" in argv) or (not getattr(sys, "frozen", False) and "--no-preview" not in argv),
                                    startup_ring=ring,
                                    from_wake=from_wake,
                                )
                            finally:
                                if ring is not None:
                                    ring.stop(ok=False)
                                if from_wake:
                                    signal_startup_ready()
                        else:
                            if from_wake:
                                signal_startup_ready()
                            print("[app] Pilot desktop already open; exiting")
            except SystemExit as error:
                if error.code not in (None, 0):
                    print(f"[app] SystemExit: {error}")
                raise
            except Exception:
                print(traceback.format_exc(), flush=True)
                raise
    except SystemExit as error:
        if from_wake:
            signal_startup_ready()
        if error.code in (None, 0) or silent:
            return
        with hidden_tk_parent() as parent:
            messagebox.showerror("Pilot", str(error) or "Pilot could not start.", parent=parent)
    except Exception as error:
        if from_wake:
            signal_startup_ready()
        if silent:
            return
        with hidden_tk_parent() as parent:
            messagebox.showerror("Pilot", str(error) or "Pilot could not start.", parent=parent)


def change_wake_setting(enabled):
    configure_wake(enabled)
    saved = read_preferences()
    if saved is not None:
        save_preferences(replace(saved, startup_listener=enabled))


def refresh_wake_registration():
    if wake_registered_command() == wake_startup_command() and wake_running():
        return
    try:
        configure_wake(True)
    except (OSError, RuntimeError) as error:
        with hidden_tk_parent() as parent:
            messagebox.showwarning("Pilot Wake Listener", str(error), parent=parent)


def sync_wake_listener():
    try:
        configure_wake(True, force_restart=True)
    except (OSError, RuntimeError):
        pass


def launch_desktop(*, start_paused=False, show_preview=True, startup_ring=None, from_wake=False):
    session_flags = ["--start-paused"] if start_paused else []
    if not show_preview:
        session_flags.append("--no-preview")
    if from_wake:
        session_flags.append("--from-wake")
    saved = read_preferences()
    if saved is not None:
        threading.Thread(target=refresh_wake_registration, daemon=True, name="wake-refresh").start()
        owns_ring = startup_ring is None and not from_wake
        ring = startup_ring
        if owns_ring:
            from pilot_ring import CursorRing

            ring = CursorRing()
            ring.start()
        try:
            t_imp = time.perf_counter()
            from pilot import parse_args, run
            print(f"[startup] import pilot took {(time.perf_counter() - t_imp) * 1000:.0f}ms", flush=True)

            run(parse_args([*saved.launch_flags(), *session_flags]), startup_ring=ring)
        finally:
            if owns_ring and ring is not None:
                ring.stop(ok=False)
            if from_wake:
                signal_startup_ready()
        return

    if startup_ring is not None:
        startup_ring.stop(ok=False)
    if from_wake:
        signal_startup_ready()
    preferences = Preferences(startup_listener=True)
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
