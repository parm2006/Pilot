"""Unit tests for Pilot startup, paths, setup preferences, and desktop launcher."""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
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
             patch.object(pilot_startup.subprocess, "run", return_value=ok), \
             patch.object(pilot_startup, "_signal_wake_stop", return_value=True) as stop_mock, \
             patch.object(pilot_startup, "session_lock", side_effect=fake_lock), \
             patch.object(pilot_startup.subprocess, "Popen", side_effect=OSError("spawn failed")):
            with self.assertRaises(OSError):
                pilot_startup.configure_wake(True)

        stop_mock.assert_called_once()
        self.assertEqual(lock_calls, [(pilot_startup.WAKE_LOCK, 2000)])
        self.assertEqual(self.reg_store[pilot_startup.RUN_VALUE], old_cmd)


class PilotSetupTests(unittest.TestCase):
    def test_preferences_defaults_and_flags(self):
        prefs = pilot_setup.Preferences()
        self.assertFalse(prefs.startup_listener)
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
        summary_off = pilot_setup.format_summary(pilot_setup.Preferences(startup_listener=False))
        summary_on = pilot_setup.format_summary(pilot_setup.Preferences(startup_listener=True, voice=False))
        self.assertIn("Wake off", summary_off)
        self.assertIn("Voice on", summary_off)
        self.assertIn("Wake on", summary_on)
        self.assertIn("Voice off", summary_on)


class PilotAppTests(unittest.TestCase):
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
             patch.object(pilot_app, "configure_wake") as cfg_mock:
            pilot_app.refresh_wake_registration()
        cfg_mock.assert_not_called()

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


if __name__ == "__main__":
    unittest.main()
