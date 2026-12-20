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

from pilot_ir import AutoCamera, IRExposureController, NightVisionSwitch, StrobeFilter, decode_ir_buffer, frame_luma, has_ir_camera
from pilot_snap import ClickSnapper, UIAElement, UIElementInfo, _dedupe_and_sort_elements, match_element_by_name
from pilot_voice import Router, VoiceEngine, parse_click_element, parse_click_number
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


class IRNightVisionTests(unittest.TestCase):
    def test_decode_ir_buffer_formats_and_stride(self):
        # NV12 limited range [16..235] -> [0..255] with row padding stride=10 for width=8
        raw_nv12 = np.zeros((4, 10), dtype=np.uint8)
        raw_nv12[:, :8] = 16
        raw_nv12[1, 2] = 235
        dec = decode_ir_buffer(raw_nv12.tobytes(), 8, 4, "NV12", stride=10)
        self.assertEqual(dec.shape, (4, 8))
        self.assertEqual(int(dec[0, 0]), 0)
        self.assertEqual(int(dec[1, 2]), 255)

        # L8 passthrough
        raw_l8 = np.arange(24, dtype=np.uint8).reshape(4, 6)
        dec_l8 = decode_ir_buffer(raw_l8, 6, 4, "L8")
        self.assertTrue(np.array_equal(dec_l8, raw_l8))

        # YUY2 extracts even Y bytes
        yuy2 = np.zeros((4, 8), dtype=np.uint8)
        yuy2[:, 0::2] = 126
        dec_yuy2 = decode_ir_buffer(yuy2, 4, 4, "YUY2")
        self.assertEqual(dec_yuy2.shape, (4, 4))
        self.assertGreater(int(dec_yuy2.mean()), 120)

        # L16 scales 16-bit dynamic range cleanly to uint8
        raw_l16 = np.full((8, 8), 1000, dtype=np.uint16)
        raw_l16[4:, 4:] = 4000
        dec_l16 = decode_ir_buffer(raw_l16.tobytes(), 8, 8, "L16")
        self.assertEqual(dec_l16.shape, (8, 8))
        self.assertGreater(int(dec_l16[5, 5]), 240)
        self.assertLess(int(dec_l16[0, 0]), 80)

    def test_strobe_filter_handles_alternating_steady_and_metadata(self):
        sf = StrobeFilter()
        # Alternating dark (15) / lit (65) Windows Hello strobe
        self.assertFalse(sf.accept(15.0))
        self.assertTrue(sf.accept(65.0))
        self.assertFalse(sf.accept(15.2))
        self.assertAlmostEqual(sf.last_ambient, 15.2)
        self.assertTrue(sf.accept(64.8))
        # Completely black startup frames rejected even with metadata=1
        self.assertFalse(sf.accept(0.0, illum_meta=1))
        self.assertTrue(sf.accept(50.0, illum_meta=1))
        self.assertFalse(sf.accept(14.0, illum_meta=0))

        # Steady always-on IR camera accepts every lit frame
        sf_steady = StrobeFilter()
        self.assertTrue(sf_steady.accept(55.0))
        self.assertTrue(sf_steady.accept(54.5))
        self.assertTrue(sf_steady.accept(55.2))

    def test_exposure_controller_deadband_and_sunlight_flood(self):
        ctl = IRExposureController(min_ticks=5_000, max_ticks=2_000_000, initial_ticks=35_000)
        # Inside comfort deadband (p92=170, sat=0%) -> never tweaks exposure
        good = np.full((60, 60), 170, dtype=np.uint8)
        for i in range(30):
            self.assertIsNone(ctl.update(good, i * 0.033))
        self.assertEqual(ctl.ticks, 35_000)
        self.assertFalse(ctl.flooded)

        # Overexposed frame -> steps exposure down after streak + interval
        bright = np.full((60, 60), 255, dtype=np.uint8)
        changes = [ctl.update(bright, 2.0 + i * 0.033) for i in range(25)]
        self.assertTrue(any(c is not None and c < 35_000 for c in changes))

        # Underexposed frame -> steps exposure up
        ctl2 = IRExposureController(min_ticks=5_000, max_ticks=2_000_000, initial_ticks=20_000)
        dim = np.full((60, 60), 60, dtype=np.uint8)
        changes2 = [ctl2.update(dim, i * 0.033) for i in range(25)]
        self.assertTrue(any(c is not None and c > 20_000 for c in changes2))

        # Direct sunlight flooding at minimum exposure -> flooded after 2.5s
        ctl3 = IRExposureController(min_ticks=5_000, max_ticks=2_000_000, initial_ticks=5_000)
        for i in range(40):
            ctl3.update(bright, i * 0.1, ambient=120.0)
        self.assertTrue(ctl3.flooded)

    def test_night_vision_switch_and_auto_camera_lifecycle(self):
        # Single cold-start black frame must NOT trigger IR
        sw = NightVisionSwitch()
        self.assertFalse(sw.want_ir(0.0, 0.0, False))
        self.assertFalse(sw.want_ir(1.0, 0.0, False))  # only 2 frames < MIN_DARK_FRAMES

        # AutoCamera switches RGB -> IR in dark room, then back to RGB on sunlight flood
        class _FakeCam:
            def __init__(self, val, name="cam", flooded=False):
                self.val = val
                self.name = name
                self.flooded = flooded
                self.released = False

            def isOpened(self):
                return not self.released

            def read(self):
                return True, np.full((32, 32, 3), self.val, dtype=np.uint8)

            def release(self):
                self.released = True

        rgb1 = _FakeCam(6, "RGB1")
        rgb2 = _FakeCam(140, "RGB2")
        ir1 = _FakeCam(120, "Surface IR", flooded=False)
        rgb_pool = [rgb2]
        cam = AutoCamera(rgb1, lambda: rgb_pool.pop(0), lambda: ir1)

        t = 0.0
        switched = False
        for _ in range(15):
            ok, f = cam.read()
            self.assertTrue(ok)
            self.assertLess(frame_luma(f), 10.0)
            t += 0.1
            if cam.notify(t, False):
                switched = True
                break
        self.assertTrue(switched)
        self.assertTrue(cam.is_ir)
        self.assertTrue(rgb1.released)

        # Sunlight flood switches back to RGB after cooldown + FLOOD_HOLD
        ir1.flooded = True
        switched_back = False
        for _ in range(70):
            t += 0.1
            if cam.notify(t, False):
                switched_back = True
                break
        self.assertTrue(switched_back)
        self.assertFalse(cam.is_ir)
        self.assertTrue(ir1.released)
        cam.release()
        self.assertTrue(rgb2.released)

    def test_auto_camera_returns_to_rgb_when_normal_light_returns(self):
        class _FakeCam:
            def __init__(self, val, name="cam", flooded=False):
                self.val = val
                self.name = name
                self.flooded = flooded
                self.released = False

            def isOpened(self):
                return not self.released

            def read(self):
                return True, np.full((32, 32, 3), self.val, dtype=np.uint8)

            def release(self):
                self.released = True

        # 1. RGB -> IR in dark room, brief light spike ignored, sustained normal light switches back
        lux = [3.0]
        rgb1 = _FakeCam(6, "RGB1")
        rgb2 = _FakeCam(140, "RGB2")
        ir1 = _FakeCam(120, "Surface IR", flooded=False)
        cam = AutoCamera(rgb1, lambda: rgb2, lambda: ir1, lux_reader=lambda: lux[0])

        t = 0.0
        switched_ir = False
        for _ in range(15):
            cam.read()
            t += 0.1
            if cam.notify(t, False):
                switched_ir = True
                break
        self.assertTrue(switched_ir)
        self.assertTrue(cam.is_ir)
        self.assertTrue(rgb1.released)

        # Past cooldown (3.0s)
        t += 3.5
        self.assertFalse(cam.notify(t, True))

        # Brief light spike (< BRIGHT_HOLD) then back to dark -> stays in IR
        lux[0] = 120.0
        for _ in range(10):  # 1.0s < 2.0s BRIGHT_HOLD
            t += 0.1
            self.assertFalse(cam.notify(t, True))
        lux[0] = 5.0
        t += 0.2
        self.assertFalse(cam.notify(t, True))
        self.assertTrue(cam.is_ir)

        # Sustained normal room light (>= BRIGHT_HOLD) with flooded=False -> switches back to RGB
        lux[0] = 110.0
        switched_rgb = False
        for _ in range(30):
            t += 0.1
            if cam.notify(t, True):
                switched_rgb = True
                break
        self.assertTrue(switched_rgb)
        self.assertFalse(cam.is_ir)
        self.assertTrue(ir1.released)
        self.assertEqual(cam._switch.last_rgb_reason, "")  # reset after switch
        cam.release()
        self.assertTrue(rgb2.released)

        # 2. Hysteresis on NightVisionSwitch: entry_lux=25 -> thr=45 (40 stays IR, 50 switches)
        sw = NightVisionSwitch()
        sw.reset(0.0, entry_lux=25.0)
        for step in range(40, 70):  # t = 4.0..6.9s
            self.assertFalse(sw.want_rgb(step * 0.1, False, ambient_lux=40.0))
        self.assertFalse(sw.want_rgb(7.0, False, ambient_lux=50.0))
        self.assertFalse(sw.want_rgb(8.5, False, ambient_lux=50.0))
        self.assertTrue(sw.want_rgb(9.1, False, ambient_lux=50.0))
        self.assertEqual(sw.last_rgb_reason, "normal_light")

        # 3. Graceful lux_reader=None (no ALS hardware): no crash, still falls back on sunlight flood
        rgb3 = _FakeCam(6, "RGB3")
        rgb4 = _FakeCam(140, "RGB4")
        ir2 = _FakeCam(120, "IR2", flooded=False)
        cam_no_als = AutoCamera(rgb3, lambda: rgb4, lambda: ir2, lux_reader=lambda: None)
        t = 0.0
        for _ in range(15):
            cam_no_als.read()
            t += 0.1
            if cam_no_als.notify(t, False):
                break
        self.assertTrue(cam_no_als.is_ir)
        for _ in range(40):
            t += 0.1
            self.assertFalse(cam_no_als.notify(t, True))
        ir2.flooded = True
        flooded_back = False
        for _ in range(40):
            t += 0.1
            if cam_no_als.notify(t, True):
                flooded_back = True
                break
        self.assertTrue(flooded_back)
        self.assertFalse(cam_no_als.is_ir)
        cam_no_als.release()

    def test_preview_render_fits_square_ir_frame_without_resizing_window(self):
        prev = object.__new__(pilot.Preview)
        prev.width, prev.height = 480, 360
        ir_frame = np.full((604, 644, 3), 100, dtype=np.uint8)
        obs = pilot.Obs(t=0.0, yaw=0.0, pitch=0.0, gaze=np.zeros(2), gaze_fresh=True,
                        blink_l=0.1, blink_r=0.1, jaw=0.0, pts=np.full((478, 2), 0.5, np.float32))
        hud = pilot.Hud(ir=True)
        out = prev.render(ir_frame, obs, hud)
        self.assertEqual(out.shape, (360, 480, 3))

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_has_ir_camera_smoke(self):
        self.assertIsInstance(has_ir_camera(use_cache=False), bool)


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
                return 27 if cam2.calls >= 3 else 255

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
        self.assertIn("unittest discover -s tests -p 'test_*.py'", wf)
        self.assertIn("py_compile", wf)
        self.assertIn("pilot_snap.py", wf)


class FastUIAAndVoiceActionTests(unittest.TestCase):
    def test_match_element_by_name_priority_and_dedupe_sort(self):
        els = _dedupe_and_sort_elements([
            ("Submit form", 50000, (100, 200, 220, 240)),
            ("Submit", 50000, (102, 202, 218, 238)),  # duplicate center, smaller -> wins
            ("Settings", 50000, (10, 10, 90, 40)),
            ("Sign In", 50005, (200, 10, 280, 40)),
        ])
        self.assertEqual([e.index for e in els], [1, 2, 3])
        self.assertEqual([e.name for e in els], ["Settings", "Sign In", "Submit"])
        self.assertEqual(match_element_by_name(els, "submit").name, "Submit")
        self.assertEqual(match_element_by_name(els, "sign in").name, "Sign In")
        self.assertEqual(match_element_by_name(els, "sett").name, "Settings")
        self.assertIsNone(match_element_by_name(els, "nonexistent button"))

    def test_parse_click_number_and_element(self):
        self.assertEqual(parse_click_number("click 12"), 12)
        self.assertEqual(parse_click_number("click twelve"), 12)
        self.assertEqual(parse_click_number("click twenty three"), 23)
        self.assertEqual(parse_click_number("number seven"), 7)
        self.assertIsNone(parse_click_number("click 0"))
        self.assertIsNone(parse_click_number("click submit"))
        self.assertEqual(parse_click_element("click submit"), "submit")
        self.assertEqual(parse_click_element("click sign in"), "sign in")
        self.assertIsNone(parse_click_element("click"))
        self.assertIsNone(parse_click_element("click here"))
        self.assertIsNone(parse_click_element("click twelve"))
        self.assertIsNone(parse_click_element("click left"))

    def test_router_routes_show_numbers_and_click_targets(self):
        from pilot_voice import load_commands
        table, _, errors = load_commands(_ROOT / "commands.json")
        self.assertEqual(errors, [])
        router = Router(table)
        self.assertEqual(router.route("show numbers").command.builtin, "show_numbers")
        self.assertEqual(router.route("hide numbers").command.builtin, "hide_numbers")
        self.assertEqual(router.route("right click").command.action.get("mouse"), "right")
        num_res = router.route("click twelve")
        self.assertEqual(num_res.command.builtin, "click_number")
        self.assertEqual(num_res.command.action["arg"], 12)
        el_res = router.route("click submit")
        self.assertEqual(el_res.command.builtin, "click_element")
        self.assertEqual(el_res.command.action["arg"], "submit")


if __name__ == "__main__":
    unittest.main()
