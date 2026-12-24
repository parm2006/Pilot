"""Windows session locks and optional registration of the wake listener."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import winreg

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE = "PilotWakeListener"
DESKTOP_LOCK = r"Local\Pilot.Desktop"
WAKE_LOCK = r"Local\Pilot.Wake"
WAKE_MIC_LOCK = r"Local\Pilot.WakeMicrophone"
WAKE_STOP_EVENT = r"Local\Pilot.WakeStop"
STARTUP_READY_EVENT = r"Local\Pilot.StartupReady"

WAIT_OBJECT_0 = 0x00000000
WAIT_ABANDONED = 0x00000080
WAIT_TIMEOUT = 0x00000102

kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
kernel.CreateMutexW.restype = wintypes.HANDLE
kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
kernel.WaitForSingleObject.restype = wintypes.DWORD
kernel.ReleaseMutex.argtypes = (wintypes.HANDLE,)
kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
kernel.OpenEventW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
kernel.OpenEventW.restype = wintypes.HANDLE
kernel.SetEvent.argtypes = (wintypes.HANDLE,)


@contextmanager
def session_lock(name, timeout_ms=0):
    handle = kernel.CreateMutexW(None, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    acquired = False
    try:
        result = kernel.WaitForSingleObject(handle, timeout_ms)
        if result not in (WAIT_OBJECT_0, WAIT_ABANDONED, WAIT_TIMEOUT):
            raise ctypes.WinError(ctypes.get_last_error())
        acquired = result != WAIT_TIMEOUT
        yield acquired
    finally:
        if acquired:
            kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)


def wait_for_wake_microphone():
    with session_lock(WAKE_MIC_LOCK, timeout_ms=6500) as free:
        if not free:
            raise RuntimeError("Pilot’s wake listener is still releasing the microphone. Try again shortly.")


def wake_command():
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    listener = Path(__file__).resolve().with_name("pilot_listener.ps1")
    return [str(powershell), "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
            "-ExecutionPolicy", "RemoteSigned", "-File", str(listener)]


def wake_startup_command():
    return subprocess.list2cmdline([*wake_command(), "-Registered"])


def wake_registered_command():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            value, _ = winreg.QueryValueEx(key, RUN_VALUE)
        return value if isinstance(value, str) else None
    except FileNotFoundError:
        return None


def wake_enabled():
    return wake_registered_command() is not None


def wake_running():
    with session_lock(WAKE_LOCK, timeout_ms=0) as free:
        return not free


def _signal_wake_stop():
    handle = kernel.OpenEventW(0x0002, False, WAKE_STOP_EVENT)  # EVENT_MODIFY_STATE
    if not handle:
        return False
    try:
        if not kernel.SetEvent(handle):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)
    return True


def signal_startup_ready():
    handle = kernel.OpenEventW(0x0002, False, STARTUP_READY_EVENT)  # EVENT_MODIFY_STATE
    if not handle:
        return False
    try:
        return bool(kernel.SetEvent(handle))
    finally:
        kernel.CloseHandle(handle)


def _write_run_value(command_line):
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, RUN_KEY, access=winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, RUN_VALUE, 0, winreg.REG_SZ, command_line)


def stop_wake_listener(timeout_ms=2500):
    if not _signal_wake_stop():
        return False
    with session_lock(WAKE_LOCK, timeout_ms=timeout_ms) as acquired:
        return bool(acquired)


def disable_wake():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, access=winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, RUN_VALUE)
    except FileNotFoundError:
        pass
    stop_wake_listener(timeout_ms=3000)


def configure_wake(enabled, *, force_restart=False):
    if not enabled:
        disable_wake()
        return
    command = wake_command()
    startup_command = subprocess.list2cmdline([*command, "-Registered"])
    if len(startup_command) > 260:
        raise RuntimeError("Pilot’s install path is too long for Windows startup. Install to a shorter folder.")
    try:
        result = subprocess.run([*command, "-Check"], capture_output=True, text=True,
                                creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Windows Speech did not respond. Try enabling the wake listener again.") from error
    if result.returncode != 0:
        detail = (result.stderr or "").strip()
        if not detail or "English Speech" in detail:
            raise RuntimeError("The wake listener needs English Speech installed in Windows Settings.")
        first_line = next((line.strip() for line in detail.splitlines() if line.strip()), detail)
        raise RuntimeError(f"Could not start the wake listener: {first_line}")
    previous_command = wake_registered_command()
    running = wake_running()
    _write_run_value(startup_command)
    if previous_command == startup_command and running and not force_restart:
        return
    if (previous_command is not None or running) and _signal_wake_stop():
        with session_lock(WAKE_LOCK, timeout_ms=4000):
            pass
    try:
        flags = subprocess.CREATE_NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen([*command, "-Registered"], creationflags=flags, close_fds=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        if previous_command is None:
            disable_wake()
        else:
            _write_run_value(previous_command)
        raise
