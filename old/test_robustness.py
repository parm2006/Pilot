import copy
import importlib.util
import json
from pathlib import Path
import queue
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_spec = importlib.util.spec_from_file_location("pilot_rob_target", _ROOT / "pilot.py")
pilot = importlib.util.module_from_spec(_spec)
sys.modules["pilot_rob_target"] = pilot
_spec.loader.exec_module(pilot)

from pilot_snap import ClickSnapper, UIElementInfo
from pilot_voice import Router, VoiceEngine
import pilot_app
import pilot_startup


class ClickSnapperTests(unittest.TestCase):
    def test_already_inside_clickable_does_not_snap(self):
        btn = UIElementInfo(control_type=50000, enabled=True, offscreen=False, rect=(100, 100, 200, 140))
        snapper = ClickSnapper(radius=36, probe_fn=lambda x, y: btn if (100 <= x <= 200 and 100 <= y <= 140) else None)
        self.assertEqual(snapper.snap(120, 110, 1920, 1080), (120, 110, False))

    def test_snaps_to_closest_clickable_button_within_radius(self):
        btn_near = UIElementInfo(control_type=50000, enabled=True, offscreen=False, rect=(115, 95, 165, 125))
        btn_far = UIElementInfo(control_type=50005, enabled=True, offscreen=False, rect=(60, 95, 80, 125))

        def probe(x, y):
            for el in (btn_near, btn_far):
                l, t, r, b = el.rect
                if l <= x <= r and t <= y <= b:
                    return el
            return UIElementInfo(control_type=50033, enabled=True, offscreen=False, rect=(0, 0, 1920, 1080))

        snapper = ClickSnapper(radius=36, probe_fn=probe)
        sx, sy, snapped = snapper.snap(100, 110, 1920, 1080)
        self.assertTrue(snapped)
        self.assertEqual((sx, sy), (140, 110))

    def test_ignores_disabled_offscreen_oversized_and_non_clickable(self):
        bad_candidates = [
            UIElementInfo(control_type=50000, enabled=False, offscreen=False, rect=(108, 95, 160, 125)),
            UIElementInfo(control_type=50000, enabled=True, offscreen=True, rect=(108, 95, 160, 125)),
            UIElementInfo(control_type=50000, enabled=True, offscreen=False, rect=(108, 95, 900, 500)),
            UIElementInfo(control_type=50020, enabled=True, offscreen=False, rect=(108, 95, 160, 125)),  # Text
        ]
        for cand in bad_candidates:
            snapper = ClickSnapper(radius=36, probe_fn=lambda x, y, c=cand: c if x > 105 else None)
            self.assertEqual(snapper.snap(100, 110, 1920, 1080), (100, 110, False))

        disabled_snapper = ClickSnapper(radius=0, probe_fn=lambda x, y: UIElementInfo(50000, True, False, (105, 95, 155, 125)))
        self.assertEqual(disabled_snapper.snap(100, 110, 1920, 1080), (100, 110, False))

    @unittest.skipUnless(sys.platform.startswith("win"), "Windows COM UIAutomation test")
    def test_live_windows_uia_smoke_test(self):
        snapper = ClickSnapper(radius=24)
        try:
            x, y, snapped = snapper.snap(100, 100, 1920, 1080)
            self.assertIsInstance(x, int)
            self.assertIsInstance(y, int)
            self.assertIsInstance(snapped, bool)
        finally:
            snapper.close()


class NightEnhancerTests(unittest.TestCase):
    def test_auto_on_off_modes_and_bright_vs_dark_frames(self):
        bright = np.full((64, 64, 3), 150, dtype=np.uint8)
        dark = np.full((64, 64, 3), 18, dtype=np.uint8)
        dark[16:48, 16:48] = 32

        enh_auto = pilot.NightEnhancer(mode="auto", dark_thr=85.0)
        out_b, on_b = enh_auto.enhance(bright)
        self.assertFalse(on_b)
        self.assertIs(out_b, bright)

        out_d, on_d = enh_auto.enhance(dark)
        self.assertTrue(on_d)
        self.assertGreater(float(out_d.mean()), float(dark.mean()) + 30.0)

        enh_on = pilot.NightEnhancer(mode="on")
        out_b2, on_b2 = enh_on.enhance(bright)
        self.assertTrue(on_b2)
        self.assertEqual(out_b2.shape, bright.shape)

        enh_off = pilot.NightEnhancer(mode="off")
        out_d2, on_d2 = enh_off.enhance(dark)
        self.assertFalse(on_d2)
        self.assertIs(out_d2, dark)

        self.assertEqual(enh_auto.cycle(), "on")
        self.assertEqual(enh_auto.cycle(), "off")
        self.assertEqual(enh_auto.cycle(), "auto")


class ReconnectTests(unittest.TestCase):
    def test_camera_reconnects_after_drop_with_backoff(self):
        W, H = 1920, 1080
        F, P = [], []
        for fx, fy, _ in pilot.CAL_POINTS:
            F.append([(fx - 0.5) * 30.0, (fy - 0.5) * 20.0, 0.0, 0.0])
            P.append([fx * (W - 1), fy * (H - 1)])
        profile = {"F": F, "P": P, "wink": copy.deepcopy(pilot.DEFAULT_WINK), "screen": [W, H]}

        class _Cam:
            def __init__(self, fail_frames=0, fail_forever=False):
                self.fail_frames = fail_frames
                self.fail_forever = fail_forever
                self.released = False
                self.calls = 0

            def read(self):
                self.calls += 1
                if self.fail_forever or self.calls > 2 and self.fail_frames > 0:
                    if self.fail_frames > 0:
                        self.fail_frames -= 1
                    return (False, None)
                return (True, np.zeros((24, 32, 3), dtype=np.uint8))

            def release(self):
                self.released = True

        cam1 = _Cam(fail_frames=100)
        cam2 = _Cam(fail_frames=0)
        reopen_calls = [0]

        def _fake_open_opt(idx, w, h):
            reopen_calls[0] += 1
            return None if reopen_calls[0] == 1 else cam2

        t_now = [0.0]

        def _fake_perf():
            t_now[0] += 0.30
            return t_now[0]

        class _Tracker:
            def __init__(self, _m):
                self.swap_eyes = False

            def process(self, _frame, t):
                return pilot.Obs(t=t, yaw=0.0, pitch=0.0, gaze=np.zeros(2), gaze_fresh=True,
                                 blink_l=0.05, blink_r=0.05, jaw=0.0, pts=np.zeros((478, 2), np.float32))

        class _Preview:
            NAME = "Pilot"

            def __init__(self, screen=None):
                self.count = 0

            def render(self, frame, obs, hud):
                return frame

            def show(self, _img):
                self.count += 1
                return ord("q") if cam2.calls >= 3 else 255

        mouse = SimpleNamespace(W=W, H=H, x=W // 2, y=H // 2, pg=Mock(),
                                move=Mock(), click=Mock(), down=Mock(), up=Mock())

        with patch.object(pilot, "check_platform"), \
             patch.object(pilot, "migrate_settings"), \
             patch.object(pilot, "Mouse", return_value=mouse), \
             patch.object(pilot, "ensure_model", return_value=_ROOT / "face_landmarker.task"), \
             patch.object(pilot, "open_camera", return_value=cam1), \
             patch.object(pilot, "open_camera_optional", side_effect=_fake_open_opt), \
             patch.object(pilot, "FaceTracker", _Tracker), \
             patch.object(pilot, "start_hotkeys", return_value=None), \
             patch.object(pilot, "load_profile", return_value=profile), \
             patch.object(pilot, "Preview", _Preview), \
             patch.object(pilot, "beep"), \
             patch.object(pilot.time, "perf_counter", side_effect=_fake_perf), \
             patch.object(pilot.time, "sleep"), \
             patch.object(pilot.cv2, "waitKey", return_value=255), \
             patch.object(pilot.cv2, "getWindowProperty", return_value=1.0), \
             patch.object(pilot.cv2, "destroyAllWindows"):
            pilot.run(pilot.parse_args(["--no-voice", "--no-click-snap"]))

        self.assertGreaterEqual(reopen_calls[0], 2)
        self.assertTrue(cam1.released)
        self.assertTrue(cam2.released)
        self.assertGreaterEqual(cam2.calls, 3)

    def test_voice_engine_reconnects_mic_on_open_error_and_stall(self):
        events = queue.Queue()
        engine = VoiceEngine(Router({}), events)
        engine._mic_stall_s = 0.05
        engine._load_whisper = lambda: None
        engine._build = lambda *a, **kw: setattr(engine, "_built_gen", engine._dirty_gen)
        engine._reset = lambda: None
        engine._step = lambda data: None

        open_count = [0]

        class _FakeStream:
            def __init__(self, **kwargs):
                open_count[0] += 1
                if open_count[0] == 1:
                    raise OSError("no mic yet")
                self.device = 0
                self.active = True
                self.cb = kwargs["callback"]
                self.idx = open_count[0]

            def __enter__(self):
                if self.idx == 2:
                    # Drop immediately after brief delay -> triggers reconnect
                    threading.Timer(0.03, lambda: setattr(self, "active", False)).start()
                else:
                    # Feed audio and halt cleanly
                    def _finish():
                        self.cb(np.zeros((10, 1), np.int16), 10, None, None)
                        time.sleep(0.03)
                        engine._halt.set()
                    threading.Timer(0.02, _finish).start()
                return self

            def __exit__(self, *args):
                return False

        fake_sd = ModuleType("sounddevice")
        fake_sd.RawInputStream = _FakeStream
        fake_sd.query_devices = lambda dev, kind: {"name": "FakeMic"}
        fake_sd._terminate = Mock()
        fake_sd._initialize = Mock()

        fake_vosk = ModuleType("vosk")
        fake_vosk.KaldiRecognizer = Mock()
        fake_vosk.Model = Mock()
        fake_vosk.SetLogLevel = Mock()

        # Make backoff wait tiny for fast deterministic test
        orig_wait = engine._halt.wait
        engine._halt.wait = lambda timeout=None: orig_wait(min(timeout, 0.02) if timeout else None)

        with patch.dict(sys.modules, {"sounddevice": fake_sd, "vosk": fake_vosk}), \
             patch("pilot_voice.ensure_vosk_model", return_value=Path(".")):
            th = threading.Thread(target=engine.run)
            th.start()
            th.join(timeout=5.0)
            self.assertFalse(th.is_alive())

        self.assertGreaterEqual(open_count[0], 3)
        self.assertGreaterEqual(fake_sd._terminate.call_count, 2)


class InstallerAndCIContractTests(unittest.TestCase):
    def test_pilot_app_stop_and_sync_wake_are_silent_on_errors(self):
        with patch.object(sys, "argv", ["Pilot.exe", "--stop-wake"]), \
             patch.object(pilot_app, "migrate_settings"), \
             patch.object(pilot_app, "stop_wake_listener", side_effect=OSError("boom")), \
             patch.object(pilot_app.messagebox, "showerror") as mock_err:
            pilot_app.main()
            mock_err.assert_not_called()

        with patch.object(sys, "argv", ["Pilot.exe", "--sync-wake"]), \
             patch.object(pilot_app, "migrate_settings"), \
             patch.object(pilot_app, "read_preferences", return_value=SimpleNamespace(startup_listener=True)), \
             patch.object(pilot_app, "configure_wake", side_effect=RuntimeError("no speech")), \
             patch.object(pilot_app.messagebox, "showerror") as mock_err:
            pilot_app.main()
            mock_err.assert_not_called()

    def test_installer_and_ci_workflow_contain_expected_hooks(self):
        iss = (_ROOT / "packaging" / "Pilot.iss").read_text(encoding="utf-8")
        self.assertIn("PrepareToInstall", iss)
        self.assertIn("--stop-wake", iss)
        self.assertIn("--sync-wake", iss)

        wf = (_ROOT / ".github" / "workflows" / "windows-release.yml").read_text(encoding="utf-8")
        self.assertIn("unittest discover -s old -p 'test_*.py'", wf)
        self.assertIn("py_compile", wf)
        self.assertIn("pilot_snap.py", wf)


if __name__ == "__main__":
    unittest.main()
