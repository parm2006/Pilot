"""Unit tests for Pilot startup, paths, setup preferences, and desktop launcher."""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import pilot_app
import pilot_paths
import pilot_setup
import pilot_startup


class FakeRegKey:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class PilotPathsTests(unittest.TestCase):
    def test_default_app_dir_handles_set_empty_and_missing_localappdata(self):
        with patch.dict(os.environ, {"LOCALAPPDATA": r"C:\Users\Test\AppData\Local"}, clear=False):
            self.assertEqual(pilot_paths._default_app_dir(), Path(r"C:\Users\Test\AppData\Local") / "Pilot")
        with patch.dict(os.environ, {"LOCALAPPDATA": ""}, clear=False):
            self.assertEqual(pilot_paths._default_app_dir(), Path.home() / ".pilot")
        env_without = {k: v for k, v in os.environ.items() if k != "LOCALAPPDATA"}
        with patch.dict(os.environ, env_without, clear=True):
            self.assertEqual(pilot_paths._default_app_dir(), Path.home() / ".pilot")

    def test_cached_data_falls_back_to_legacy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app_dir, legacy_dir = root / "app", root / "legacy"
            app_dir.mkdir()
            legacy_dir.mkdir()
            (legacy_dir / "model.bin").write_bytes(b"legacy")

            with patch.object(pilot_paths, "APP_DIR", app_dir), patch.object(pilot_paths, "LEGACY_DIR", legacy_dir):
                self.assertEqual(pilot_paths.cached_data("model.bin"), legacy_dir / "model.bin")
                (app_dir / "model.bin").write_bytes(b"current")
                self.assertEqual(pilot_paths.cached_data("model.bin"), app_dir / "model.bin")

    def test_migrate_settings_atomic_copy_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app_dir, legacy_dir = root / "app", root / "legacy"
            legacy_dir.mkdir()
            (legacy_dir / "setup.json").write_text('{"old": true}', encoding="utf-8")
            (legacy_dir / "profile.json").write_text('{"profile": 1}', encoding="utf-8")
            app_dir.mkdir()
            (app_dir / "profile.json").write_text('{"profile": 2}', encoding="utf-8")

            with patch.object(pilot_paths, "APP_DIR", app_dir), patch.object(pilot_paths, "LEGACY_DIR", legacy_dir):
                pilot_paths.migrate_settings()

            self.assertEqual((app_dir / "setup.json").read_text(encoding="utf-8"), '{"old": true}')
            self.assertEqual((app_dir / "profile.json").read_text(encoding="utf-8"), '{"profile": 2}')
            self.assertEqual(sorted(p.name for p in app_dir.iterdir()), ["profile.json", "setup.json"])

    def test_migrate_settings_guards_oserror_and_cleans_temp(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app_dir, legacy_dir = root / "app", root / "legacy"
            legacy_dir.mkdir()
            (legacy_dir / "setup.json").write_text("{}", encoding="utf-8")

            with patch.object(pilot_paths, "APP_DIR", app_dir), \
                 patch.object(pilot_paths, "LEGACY_DIR", legacy_dir), \
                 patch.object(Path, "read_bytes", side_effect=OSError("locked")):
                pilot_paths.migrate_settings()

            self.assertFalse((app_dir / "setup.json").exists())

    def test_session_log_writes_timestamped_lines_and_caps_size(self):
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "pilot.log"
            log_path.write_text("old-line\n" * 60000, encoding="utf-8")
            self.assertGreater(log_path.stat().st_size, pilot_paths._MAX_LOG_BYTES)
            with patch.object(pilot_paths, "LOG_PATH", log_path), \
                    pilot_paths.session_log("unit-test", log_path=log_path):
                print("hello pilot log")
            contents = log_path.read_text(encoding="utf-8")
            self.assertIn("=== Pilot session started (unit-test) ===", contents)
            self.assertIn("hello pilot log", contents)
            self.assertIn("=== Pilot session ended ===", contents)
            self.assertLess(log_path.stat().st_size, pilot_paths._MAX_LOG_BYTES)


class PilotStartupTests(unittest.TestCase):
    def setUp(self):
        self.reg_store = {}

    def _open_key(self, _root, _subkey, access=0):
        return FakeRegKey(self.reg_store)

    def _query_value(self, key, name):
        if name not in key.store:
            raise FileNotFoundError(name)
        return (key.store[name], 1)

    def _set_value(self, key, name, _reserved, _type, value):
        key.store[name] = value

    def _delete_value(self, key, name):
        if name not in key.store:
            raise FileNotFoundError(name)
        del key.store[name]

    def _patch_registry(self):
        return patch.multiple(
            pilot_startup.winreg,
            OpenKey=self._open_key,
            CreateKeyEx=self._open_key,
            QueryValueEx=self._query_value,
            SetValueEx=self._set_value,
            DeleteValue=self._delete_value,
        )

    def test_wake_command_and_startup_command(self):
        with patch.dict(os.environ, {"SystemRoot": r"C:\Windows"}, clear=False):
            cmd = pilot_startup.wake_command()
            self.assertTrue(cmd[0].endswith(r"WindowsPowerShell\v1.0\powershell.exe"))
            self.assertIn("-WindowStyle", cmd)
            self.assertIn("Hidden", cmd)
            self.assertTrue(cmd[-1].endswith("pilot_listener.ps1"))
            self.assertIn("-Registered", pilot_startup.wake_startup_command())

    def test_configure_wake_surfaces_non_speech_stderr(self):
        fake_cmd = [r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe", "-File", r"C:\Pilot\pilot_listener.ps1"]
        failed = subprocess.CompletedProcess(
            args=fake_cmd,
            returncode=1,
            stdout="",
            stderr="pilot_listener.ps1 : Running scripts is disabled on this system.\nAt line:1 char:1",
        )
        with patch.object(pilot_startup, "wake_command", return_value=fake_cmd), \
             patch.object(pilot_startup.subprocess, "run", return_value=failed):
            with self.assertRaises(RuntimeError) as ctx:
                pilot_startup.configure_wake(True)
        self.assertIn("Running scripts is disabled", str(ctx.exception))

    def test_configure_wake_preserves_friendly_english_speech_error(self):
        fake_cmd = [r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe", "-File", r"C:\Pilot\pilot_listener.ps1"]
        for stderr in ("Install English Speech in Windows Settings to use the Pilot wake listener.", ""):
            with self.subTest(stderr=stderr):
                failed = subprocess.CompletedProcess(args=fake_cmd, returncode=1, stdout="", stderr=stderr)
                with patch.object(pilot_startup, "wake_command", return_value=fake_cmd), \
                     patch.object(pilot_startup.subprocess, "run", return_value=failed):
                    with self.assertRaises(RuntimeError) as ctx:
                        pilot_startup.configure_wake(True)
                self.assertIn("English Speech", str(ctx.exception))

    def test_configure_wake_rejects_overlong_startup_command(self):
        long_cmd = ["powershell.exe", "-File", "C:\\" + ("a" * 260) + "\\pilot_listener.ps1"]
        with patch.object(pilot_startup, "wake_command", return_value=long_cmd):
            with self.assertRaises(RuntimeError) as ctx:
                pilot_startup.configure_wake(True)
        self.assertIn("too long", str(ctx.exception))

    def test_configure_wake_timeout_error(self):
        fake_cmd = ["powershell.exe", "-File", r"C:\Pilot\pilot_listener.ps1"]
        with patch.object(pilot_startup, "wake_command", return_value=fake_cmd), \
             patch.object(pilot_startup.subprocess, "run", side_effect=subprocess.TimeoutExpired(fake_cmd, 15)):
            with self.assertRaises(RuntimeError) as ctx:
                pilot_startup.configure_wake(True)
        self.assertIn("did not respond", str(ctx.exception))

    def test_configure_wake_rollback_when_not_previously_registered(self):
        fake_cmd = ["powershell.exe", "-File", r"C:\Pilot\pilot_listener.ps1"]
        ok = subprocess.CompletedProcess(args=fake_cmd, returncode=0, stdout="en-US\n", stderr="")
        with self._patch_registry(), \
             patch.object(pilot_startup, "wake_command", return_value=fake_cmd), \
             patch.object(pilot_startup, "wake_running", return_value=False), \
             patch.object(pilot_startup.subprocess, "run", return_value=ok), \
             patch.object(pilot_startup, "_signal_wake_stop", return_value=False), \
             patch.object(pilot_startup.subprocess, "Popen", side_effect=OSError("spawn failed")):
            with self.assertRaises(OSError):
                pilot_startup.configure_wake(True)
            self.assertNotIn(pilot_startup.RUN_VALUE, self.reg_store)

    def test_configure_wake_stops_stale_listener_and_restores_previous_value_on_error(self):
        old_cmd = r'powershell.exe -File C:\OldPilot\pilot_listener.ps1 -Registered'
        self.reg_store[pilot_startup.RUN_VALUE] = old_cmd
        fake_cmd = ["powershell.exe", "-File", r"C:\NewPilot\pilot_listener.ps1"]
        ok = subprocess.CompletedProcess(args=fake_cmd, returncode=0, stdout="en-US\n", stderr="")

        @contextmanager
        def fake_lock(name, timeout_ms=0):
            lock_calls.append((name, timeout_ms))
            yield True

        lock_calls = []
        with self._patch_registry(), \
             patch.object(pilot_startup, "wake_command", return_value=fake_cmd), \
             patch.object(pilot_startup, "wake_running", return_value=True), \
             patch.object(pilot_startup.subprocess, "run", return_value=ok), \
             patch.object(pilot_startup, "_signal_wake_stop", return_value=True) as stop_mock, \
             patch.object(pilot_startup, "session_lock", side_effect=fake_lock), \
             patch.object(pilot_startup.subprocess, "Popen", side_effect=OSError("spawn failed")):
            with self.assertRaises(OSError):
                pilot_startup.configure_wake(True)

        stop_mock.assert_called_once()
        self.assertEqual(lock_calls, [(pilot_startup.WAKE_LOCK, 4000)])
        self.assertEqual(self.reg_store[pilot_startup.RUN_VALUE], old_cmd)

    def test_configure_wake_spawns_detached_process_group(self):
        fake_cmd = ["powershell.exe", "-File", r"C:\Pilot\pilot_listener.ps1"]
        ok = subprocess.CompletedProcess(args=fake_cmd, returncode=0, stdout="en-US\n", stderr="")
        with self._patch_registry(), \
             patch.object(pilot_startup, "wake_command", return_value=fake_cmd), \
             patch.object(pilot_startup, "wake_running", return_value=False), \
             patch.object(pilot_startup.subprocess, "run", return_value=ok), \
             patch.object(pilot_startup, "_signal_wake_stop", return_value=False), \
             patch.object(pilot_startup.subprocess, "Popen") as popen_mock:
            pilot_startup.configure_wake(True)

        expected_flags = subprocess.CREATE_NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        popen_mock.assert_called_once()
        self.assertEqual(popen_mock.call_args.args[0], [*fake_cmd, "-Registered"])
        self.assertEqual(popen_mock.call_args.kwargs["creationflags"], expected_flags)
        self.assertTrue(popen_mock.call_args.kwargs["close_fds"])

    def test_configure_wake_skips_restart_when_already_registered_and_running(self):
        fake_cmd = ["powershell.exe", "-File", r"C:\Pilot\pilot_listener.ps1"]
        self.reg_store[pilot_startup.RUN_VALUE] = subprocess.list2cmdline([*fake_cmd, "-Registered"])
        ok = subprocess.CompletedProcess(args=fake_cmd, returncode=0, stdout="en-US\n", stderr="")
        with self._patch_registry(), \
             patch.object(pilot_startup, "wake_command", return_value=fake_cmd), \
             patch.object(pilot_startup, "wake_running", return_value=True), \
             patch.object(pilot_startup.subprocess, "run", return_value=ok), \
             patch.object(pilot_startup, "_signal_wake_stop") as stop_mock, \
             patch.object(pilot_startup.subprocess, "Popen") as popen_mock:
            pilot_startup.configure_wake(True)

        stop_mock.assert_not_called()
        popen_mock.assert_not_called()

    def test_configure_wake_starts_listener_when_registered_but_not_running(self):
        fake_cmd = ["powershell.exe", "-File", r"C:\Pilot\pilot_listener.ps1"]
        self.reg_store[pilot_startup.RUN_VALUE] = subprocess.list2cmdline([*fake_cmd, "-Registered"])
        ok = subprocess.CompletedProcess(args=fake_cmd, returncode=0, stdout="en-US\n", stderr="")
        with self._patch_registry(), \
             patch.object(pilot_startup, "wake_command", return_value=fake_cmd), \
             patch.object(pilot_startup, "wake_running", return_value=False), \
             patch.object(pilot_startup.subprocess, "run", return_value=ok), \
             patch.object(pilot_startup, "_signal_wake_stop", return_value=False), \
             patch.object(pilot_startup.subprocess, "Popen") as popen_mock:
            pilot_startup.configure_wake(True)

        popen_mock.assert_called_once()

    def test_configure_wake_force_restart_restarts_running_listener(self):
        fake_cmd = ["powershell.exe", "-File", r"C:\Pilot\pilot_listener.ps1"]
        self.reg_store[pilot_startup.RUN_VALUE] = subprocess.list2cmdline([*fake_cmd, "-Registered"])
        ok = subprocess.CompletedProcess(args=fake_cmd, returncode=0, stdout="en-US\n", stderr="")

        @contextmanager
        def fake_lock(name, timeout_ms=0):
            yield True

        with self._patch_registry(), \
             patch.object(pilot_startup, "wake_command", return_value=fake_cmd), \
             patch.object(pilot_startup, "wake_running", return_value=True), \
             patch.object(pilot_startup.subprocess, "run", return_value=ok), \
             patch.object(pilot_startup, "_signal_wake_stop", return_value=True) as stop_mock, \
             patch.object(pilot_startup, "session_lock", side_effect=fake_lock), \
             patch.object(pilot_startup.subprocess, "Popen") as popen_mock:
            pilot_startup.configure_wake(True, force_restart=True)

        stop_mock.assert_called_once()
        popen_mock.assert_called_once()


class PilotSetupTests(unittest.TestCase):
    def test_preferences_defaults_and_flags(self):
        prefs = pilot_setup.Preferences()
        self.assertTrue(prefs.startup_listener)
        self.assertEqual(prefs.launch_flags(), ["--input", "head"])

        custom = pilot_setup.Preferences(
            primary_eye="right",
            tracking="hybrid",
            voice=False,
            palm_mute=False,
            startup_listener=True,
        )
        self.assertEqual(custom.launch_flags(), ["--input", "hybrid", "--right", "--no-voice", "--no-hand-mute"])

    def test_preferences_validation(self):
        with self.assertRaises(ValueError):
            pilot_setup.Preferences(primary_eye="both")
        with self.assertRaises(ValueError):
            pilot_setup.Preferences(tracking="nose")
        with self.assertRaises(ValueError):
            pilot_setup.Preferences(voice=1)
        with self.assertRaises(ValueError):
            pilot_setup.Preferences(startup_listener="yes")

    def test_format_summary_includes_wake_status(self):
        summary_on = pilot_setup.format_summary(pilot_setup.Preferences(startup_listener=True, voice=False))
        self.assertIn("Wake always on", summary_on)
        self.assertIn("Voice off", summary_on)

    def test_pilot_svg_and_ico_assets_exist_and_resolve(self):
        import numpy as np
        from PIL import Image

        root = Path(__file__).resolve().parent.parent
        svg_text = (root / "assets" / "pilot-icon.svg").read_text(encoding="utf-8")
        self.assertIn("<svg", svg_text)
        self.assertIn("<linearGradient", svg_text)
        for old_color in ("#4ADE80", "#22C55E", "#0EA5E9", "#8EF0C8", "#32B894"):
            self.assertNotIn(old_color, svg_text.upper())
        # Transparent background (no rect or circle backing shape)
        self.assertNotIn("<rect", svg_text)
        self.assertNotIn("<circle", svg_text)
        ico = pilot_setup.icon_path()
        self.assertIsNotNone(ico)
        self.assertEqual(ico, root / "packaging" / "pilot.ico")
        self.assertGreater(ico.stat().st_size, 1024)
        with Image.open(ico) as ico_img:
            rgba = np.asarray(ico_img.convert("RGBA"))
            self.assertEqual(int(rgba[0, 0, 3]), 0)
            opaque = rgba[rgba[:, :, 3] > 200]
            self.assertGreater(len(opaque), 50)
            self.assertLessEqual(int(np.max(np.abs(opaque[:, 0].astype(int) - opaque[:, 1].astype(int)))), 10)
            self.assertLessEqual(int(np.max(np.abs(opaque[:, 1].astype(int) - opaque[:, 2].astype(int)))), 10)


class PilotAppTests(unittest.TestCase):
    def setUp(self):
        self._tmp_log_dir = TemporaryDirectory()
        self.addCleanup(self._tmp_log_dir.cleanup)
        tmp_log = Path(self._tmp_log_dir.name) / "pilot.log"
        orig_session_log = pilot_app.session_log
        p = patch.object(pilot_app, "session_log", lambda header="": orig_session_log(header, log_path=tmp_log))
        p.start()
        self.addCleanup(p.stop)

    def test_main_disable_wake_is_silent_on_error(self):
        with patch.object(sys, "argv", ["Pilot.exe", "--disable-wake"]), \
             patch.object(pilot_app, "migrate_settings"), \
             patch.object(pilot_app, "change_wake_setting", side_effect=RuntimeError("boom")) as change_mock, \
             patch.object(pilot_app.messagebox, "showerror") as error_mock:
            pilot_app.main()
        change_mock.assert_called_once_with(False)
        error_mock.assert_not_called()

    def test_main_ignores_system_exit_zero_and_none(self):
        for code in (0, None):
            with self.subTest(code=code):
                with patch.object(sys, "argv", ["Pilot.exe"]), \
                     patch.object(pilot_app, "migrate_settings", side_effect=SystemExit(code)), \
                     patch.object(pilot_app.messagebox, "showerror") as error_mock:
                    pilot_app.main()
                error_mock.assert_not_called()

    def test_main_uses_hidden_tk_parent_on_error(self):
        fake_root = MagicMock()
        with patch.object(sys, "argv", ["Pilot.exe"]), \
             patch.object(pilot_app, "migrate_settings", side_effect=RuntimeError("camera failed")), \
             patch.object(pilot_app.tk, "Tk", return_value=fake_root), \
             patch.object(pilot_app.messagebox, "showerror") as error_mock:
            pilot_app.main()
        fake_root.withdraw.assert_called_once()
        error_mock.assert_called_once_with("Pilot", "camera failed", parent=fake_root)
        fake_root.destroy.assert_called_once()

    def test_main_acquires_desktop_lock_with_timeout(self):
        captured = []

        @contextmanager
        def fake_lock(name, timeout_ms=0):
            captured.append((name, timeout_ms))
            yield False

        with patch.object(sys, "argv", ["Pilot.exe"]), \
             patch.object(pilot_app, "migrate_settings"), \
             patch.object(pilot_app, "session_lock", side_effect=fake_lock):
            pilot_app.main()
        self.assertEqual(captured, [(pilot_app.DESKTOP_LOCK, 250)])

    def test_refresh_wake_registration_updates_mismatched_path(self):
        with patch.object(pilot_app, "wake_registered_command", return_value="old_cmd"), \
             patch.object(pilot_app, "wake_startup_command", return_value="new_cmd"), \
             patch.object(pilot_app, "configure_wake") as cfg_mock:
            pilot_app.refresh_wake_registration()
        cfg_mock.assert_called_once_with(True)

    def test_refresh_wake_registration_skips_matching_path(self):
        with patch.object(pilot_app, "wake_registered_command", return_value="same_cmd"), \
             patch.object(pilot_app, "wake_startup_command", return_value="same_cmd"), \
             patch.object(pilot_app, "wake_running", return_value=True), \
             patch.object(pilot_app, "configure_wake") as cfg_mock:
            pilot_app.refresh_wake_registration()
        cfg_mock.assert_not_called()

    @unittest.skipUnless(sys.platform.startswith("win"), "Windows event test")
    def test_signal_startup_ready_handles_missing_and_live_event(self):
        import ctypes
        from ctypes import wintypes

        missing_name = f"Local\\Pilot.TestMissing.{os.getpid()}"
        with patch.object(pilot_startup, "STARTUP_READY_EVENT", missing_name):
            self.assertFalse(pilot_startup.signal_startup_ready())

        live_name = f"Local\\Pilot.TestReady.{os.getpid()}"
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateEventW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR)
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k32.WaitForSingleObject.restype = wintypes.DWORD
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        ev = k32.CreateEventW(None, True, False, live_name)
        self.assertTrue(ev)
        try:
            with patch.object(pilot_startup, "STARTUP_READY_EVENT", live_name):
                self.assertTrue(pilot_startup.signal_startup_ready())
            self.assertEqual(k32.WaitForSingleObject(ev, 0), pilot_startup.WAIT_OBJECT_0)
        finally:
            k32.CloseHandle(ev)

    def test_sync_wake_listener_always_enables_permanent_listener(self):
        with patch.object(pilot_app, "configure_wake") as cfg_mock:
            pilot_app.sync_wake_listener()
        cfg_mock.assert_called_once_with(True, force_restart=True)

    def test_refresh_wake_registration_warns_non_fatally_on_error(self):
        fake_root = MagicMock()
        with patch.object(pilot_app, "wake_registered_command", return_value="old_cmd"), \
             patch.object(pilot_app, "wake_startup_command", return_value="new_cmd"), \
             patch.object(pilot_app, "configure_wake", side_effect=RuntimeError("no speech")), \
             patch.object(pilot_app.tk, "Tk", return_value=fake_root), \
             patch.object(pilot_app.messagebox, "showwarning") as warn_mock:
            pilot_app.refresh_wake_registration()
        fake_root.withdraw.assert_called_once()
        warn_mock.assert_called_once_with("Pilot Wake Listener", "no speech", parent=fake_root)
        fake_root.destroy.assert_called_once()

    def test_launch_desktop_shows_preview_by_default_for_dev_and_allows_no_preview(self):
        saved = pilot_setup.Preferences()
        captured_argv = []
        fake_pilot = MagicMock()
        fake_pilot.parse_args.side_effect = lambda argv: (captured_argv.append(list(argv)), argv)[1]

        with patch.object(pilot_app, "read_preferences", return_value=saved), \
             patch.object(pilot_app, "refresh_wake_registration"), \
             patch("pilot_ring.CursorRing") as ring_cls, \
             patch.dict(sys.modules, {"pilot": fake_pilot}):
            pilot_app.launch_desktop()
            pilot_app.launch_desktop(show_preview=False)

        self.assertNotIn("--no-preview", captured_argv[0])
        self.assertIn("--no-preview", captured_argv[1])
        self.assertEqual(ring_cls.return_value.start.call_count, 2)
        self.assertEqual(ring_cls.return_value.stop.call_count, 2)

    def test_launch_desktop_from_wake_skips_duplicate_ring_and_forwards_flag(self):
        saved = pilot_setup.Preferences()
        captured_argv = []
        fake_pilot = MagicMock()
        fake_pilot.parse_args.side_effect = lambda argv: (captured_argv.append(list(argv)), argv)[1]

        with patch.object(pilot_app, "read_preferences", return_value=saved), \
             patch.object(pilot_app, "refresh_wake_registration"), \
             patch.object(pilot_app, "signal_startup_ready") as ready_mock, \
             patch("pilot_ring.CursorRing") as ring_cls, \
             patch.dict(sys.modules, {"pilot": fake_pilot}):
            pilot_app.launch_desktop(from_wake=True)

        self.assertIn("--from-wake", captured_argv[0])
        ring_cls.assert_not_called()
        ready_mock.assert_called_once()

    def test_main_hides_preview_by_default_when_frozen(self):
        @contextmanager
        def acquired_lock(_name, timeout_ms=0):
            yield True

        for frozen, argv, expected in (
            (False, ["pilot_app.py"], True),
            (True, ["Pilot.exe"], False),
            (True, ["Pilot.exe", "--preview"], True),
            (False, ["pilot_app.py", "--no-preview"], False),
        ):
            with self.subTest(frozen=frozen, argv=argv):
                with patch.object(sys, "argv", argv), \
                     patch.object(sys, "frozen", frozen, create=True), \
                     patch.object(pilot_app, "migrate_settings"), \
                     patch.object(pilot_app, "session_lock", side_effect=acquired_lock), \
                     patch.object(pilot_app, "wait_for_wake_microphone"), \
                     patch.object(pilot_app, "launch_desktop") as launch_mock, \
                     patch("pilot_ring.CursorRing"):
                    pilot_app.main()
                self.assertEqual(launch_mock.call_args.kwargs["show_preview"], expected)

    def test_cursor_ring_start_stop_idempotent(self):
        import pilot_ring

        ring = pilot_ring.CursorRing()
        ring.start()
        ring.stop(ok=False)
        ring.stop(ok=True)
        self.assertTrue(ring._stopped)

    def test_cursor_ring_geometry_scales_and_centers_around_cursor(self):
        import pilot_ring

        sz96, r96, _, dx96, dy96 = pilot_ring._ring_geometry(96)
        sz144, r144, _, dx144, dy144 = pilot_ring._ring_geometry(144)
        self.assertEqual(sz96, 56)
        self.assertEqual(sz144, 84)
        self.assertAlmostEqual(r144 / r96, 1.5, places=2)
        # Centered around cursor hotspot (offset places ring middle near cursor center).
        self.assertLess(dx96, -15)
        self.assertLess(dy96, -15)
        self.assertLess(dx144, dx96)
        self.assertLess(dy144, dy96)

    def test_mic_bitmap_alignment_and_cursor_lifecycle(self):
        import pilot_ring

        for sz in (32, 48, 64):
            color, mask, stride = pilot_ring._render_mic_bitmap(sz)
            self.assertEqual(len(color), sz * sz * 4)
            self.assertEqual(stride, ((sz + 31) // 32) * 4)
            self.assertEqual(stride % 4, 0)
            self.assertEqual(len(mask), stride * sz)
            # Icon must contain both opaque mic pixels and transparent background pixels.
            self.assertTrue(any(mask[i] != 0xFF for i in range(len(mask))))
            self.assertEqual(mask[0], 0xFF)

        mc = pilot_ring.MicCursor(enabled=True)
        fake_user32 = MagicMock()
        fake_user32.CopyIcon.side_effect = lambda h: h + 1
        fake_user32.SetSystemCursor.return_value = True
        fake_user32.SystemParametersInfoW.return_value = True
        with patch.object(pilot_ring, "_create_mic_hcursor", return_value=100), \
             patch.object(pilot_ring, "_win_user32", return_value=fake_user32), \
             patch.object(pilot_ring.atexit, "register"):
            self.assertTrue(mc.show())
            # Calling show again while active is a no-op.
            self.assertTrue(mc.show())
            self.assertEqual(fake_user32.SetSystemCursor.call_count, len(pilot_ring._SYSTEM_CURSOR_ROLES))
            self.assertTrue(mc.restore())
            fake_user32.SystemParametersInfoW.assert_called_once_with(
                pilot_ring._SPI_SETCURSORS, 0, None, 0
            )
            # Restoring again when inactive is a safe no-op.
            self.assertFalse(mc.restore())

    def test_pilot_bitmap_alignment_cursor_theme_and_wizard_banners(self):
        from PIL import Image
        import pilot_ring

        for sz in (32, 48, 64):
            color, mask, stride = pilot_ring._render_pilot_bitmap(sz)
            self.assertEqual(len(color), sz * sz * 4)
            self.assertEqual(stride, ((sz + 31) // 32) * 4)
            self.assertEqual(stride % 4, 0)
            self.assertEqual(len(mask), stride * sz)
            hx, hy = pilot_ring._pilot_hotspot(sz)
            # Nose tip sits right at the hotspot and is opaque.
            off = (hy * sz + hx) * 4
            self.assertGreater(color[off + 3], 128)
            self.assertTrue(any(mask[i] != 0xFF for i in range(len(mask))))
            self.assertTrue(any(mask[i] == 0xFF for i in range(len(mask))))

        theme = pilot_ring.CursorTheme(enabled=True)
        fake_user32 = MagicMock()
        fake_user32.CopyIcon.side_effect = lambda h: h + 1
        fake_user32.SetSystemCursor.return_value = True
        fake_user32.SystemParametersInfoW.return_value = True
        with patch.object(pilot_ring, "_create_pilot_hcursor", return_value=200), \
             patch.object(pilot_ring, "_create_mic_hcursor", return_value=300), \
             patch.object(pilot_ring, "_win_user32", return_value=fake_user32), \
             patch.object(pilot_ring.atexit, "register"):
            self.assertTrue(theme.set_mode("pilot"))
            self.assertEqual(fake_user32.SetSystemCursor.call_count, len(pilot_ring._ACTIVE_CURSOR_ROLES))
            self.assertTrue(theme.set_mode("pilot"))  # idempotent no-op
            self.assertEqual(fake_user32.SetSystemCursor.call_count, len(pilot_ring._ACTIVE_CURSOR_ROLES))
            self.assertTrue(theme.set_mode("mic"))
            self.assertEqual(
                fake_user32.SetSystemCursor.call_count,
                len(pilot_ring._ACTIVE_CURSOR_ROLES) + len(pilot_ring._SYSTEM_CURSOR_ROLES),
            )
            # Coming back from full-mic to pilot restores OCR_IBEAM via SPI_SETCURSORS first.
            self.assertTrue(theme.set_mode("pilot"))
            self.assertEqual(fake_user32.SystemParametersInfoW.call_count, 1)
            self.assertTrue(theme.restore())
            self.assertEqual(fake_user32.SystemParametersInfoW.call_count, 2)

        root = Path(__file__).resolve().parent.parent
        with Image.open(root / "packaging" / "wizard-banner.bmp") as banner:
            self.assertEqual(banner.size, (164, 314))
            self.assertEqual(banner.getpixel((0, 0)), (255, 255, 255))
        with Image.open(root / "packaging" / "wizard-small.bmp") as small:
            self.assertEqual(small.size, (55, 55))
            self.assertEqual(small.getpixel((0, 0)), (255, 255, 255))
        iss = (root / "packaging" / "Pilot.iss").read_text(encoding="utf-8")
        self.assertIn("WizardImageFile=wizard-banner.bmp", iss)
        self.assertIn("WizardSmallImageFile=wizard-small.bmp", iss)
        setup_src = (root / "pilot_setup.py").read_text(encoding="utf-8")
        self.assertNotIn("#24252A", setup_src)
        self.assertNotIn("(36, 37, 42, 255)", setup_src)

        import numpy as np
        c48, _, _ = pilot_ring._render_pilot_bitmap(48)
        arr48 = np.frombuffer(c48, np.uint8).reshape(48, 48, 4)
        self.assertEqual(int(arr48[0, 0, 3]), 0)
        op48 = arr48[arr48[:, :, 3] > 200]
        self.assertGreater(len(op48), 50)
        self.assertLessEqual(int(np.max(np.abs(op48[:, 2].astype(int) - op48[:, 1].astype(int)))), 10)
        self.assertLessEqual(int(np.max(np.abs(op48[:, 1].astype(int) - op48[:, 0].astype(int)))), 10)

    @unittest.skipUnless(sys.platform.startswith("win"), "Windows ctypes regression test")
    def test_cursor_ring_does_not_break_pyautogui_position(self):
        import time
        import pyautogui
        import pilot_ring

        ring = pilot_ring.CursorRing()
        ring.start()
        try:
            time.sleep(0.1)
            pos = pyautogui.position()
            self.assertEqual(len(pos), 2)
        finally:
            ring.stop(ok=False)


if __name__ == "__main__":
    unittest.main()
