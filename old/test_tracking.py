import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_spec = importlib.util.spec_from_file_location("pilot_root", _ROOT / "pilot.py")
pilot = importlib.util.module_from_spec(_spec)
sys.modules["pilot_root"] = pilot
_spec.loader.exec_module(pilot)

Controls = pilot.Controls
CursorEngine = pilot.CursorEngine
DEFAULT_WINK = pilot.DEFAULT_WINK
EYE_L = pilot.EYE_L
EYE_L_LIDS = pilot.EYE_L_LIDS
EYE_R = pilot.EYE_R
EYE_R_LIDS = pilot.EYE_R_LIDS
FaceTracker = pilot.FaceTracker
KEYMAP = pilot.KEYMAP
OneEuro = pilot.OneEuro
WinkDetector = pilot.WinkDetector
parse_args = pilot.parse_args


class _LinearMapper:
    """Identity-like synthetic mapper: [yaw, pitch, gx, gy] -> screen pixels."""

    def __init__(self, W=1920, H=1080):
        self.centre = np.array([(W - 1) / 2.0, (H - 1) / 2.0])

    def predict(self, feats):
        f = np.asarray(feats, float)
        return self.centre + np.array([f[0], f[1]])


class ControlsTests(unittest.TestCase):
    def test_push_take_and_clear(self):
        ctl = Controls()
        ctl.push("pause")
        ctl.push("reset")
        self.assertTrue(ctl.take("pause"))
        self.assertFalse(ctl.take("pause"))
        ctl.clear()
        self.assertFalse(ctl.take("reset"))

    def test_concurrent_push_and_take_is_thread_safe(self):
        ctl = Controls()
        errors = []

        def producer(prefix):
            try:
                for i in range(200):
                    ctl.push(f"{prefix}_{i}")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def consumer(prefix):
            try:
                for i in range(200):
                    ctl.take(f"{prefix}_{i}")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            threading.Thread(target=producer, args=("a",)),
            threading.Thread(target=producer, args=("b",)),
            threading.Thread(target=consumer, args=("a",)),
            threading.Thread(target=consumer, args=("b",)),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        self.assertEqual(errors, [])
        ctl.clear()
        self.assertFalse(ctl.take("a_0"))


class WinkDetectorTests(unittest.TestCase):
    def _make_detector(self):
        return WinkDetector(copy.deepcopy(DEFAULT_WINK), long_hold=0.18, min_frames=2)

    def test_primary_wink_clicks_at_frames_4_11_18_and_rearms(self):
        det = self._make_detector()
        fired_frames = []
        t = 1.0
        for frame in range(1, 22):
            t += 1.0 / 30.0
            ev = det.update(t, 0.85, 0.05)
            if any(side == "left" for side, _ in ev):
                fired_frames.append(frame)
        self.assertEqual(fired_frames, [4, 11, 18])

        # Reopen eye to re-arm, then confirm quick 4-frame wink clicks again.
        t += 1.0 / 30.0
        det.update(t, 0.05, 0.05)
        rearmed_frames = []
        for frame in range(1, 8):
            t += 1.0 / 30.0
            ev = det.update(t, 0.85, 0.05)
            if any(side == "left" for side, _ in ev):
                rearmed_frames.append(frame)
        self.assertEqual(rearmed_frames, [4])

    def test_quick_wink_with_sympathetic_squint_clicks_while_blink_never_clicks(self):
        det = self._make_detector()
        t = 1.0
        clicks = []
        # Quick 4-frame single-eye wink with mild sympathetic squint on right eye (0.54 vs 0.38)
        for _ in range(4):
            t += 1.0 / 30.0
            clicks.extend(side for side, _ in det.update(t, 0.54, 0.38) if side == "left")
        self.assertEqual(clicks, ["left"])

        # Reopen, then symmetric blink (even slightly uneven 0.78 vs 0.70) must NEVER click
        t += 1.0 / 30.0
        det.update(t, 0.15, 0.15)
        blink_clicks = []
        for _ in range(8):
            t += 1.0 / 30.0
            blink_clicks.extend(side for side, _ in det.update(t, 0.78, 0.70) if side in ("left", "right"))
        self.assertEqual(blink_clicks, [])

    def test_primary_wink_survives_single_frame_sympathetic_squint_dip(self):
        det = self._make_detector()
        t = 1.0
        clicks = []
        # Peak 0.85, then 1 frame where left is still closed (0.50 >= close_l) but right twitches (0.40).
        for bl, br in ((0.85, 0.05), (0.85, 0.05), (0.50, 0.40), (0.85, 0.05), (0.85, 0.05)):
            t += 1.0 / 30.0
            clicks.extend(side for side, _ in det.update(t, bl, br) if side == "left")
        self.assertEqual(clicks, ["left"])

        # Reopening below close_l with a sharp drop from peak still resets immediately.
        t += 1.0 / 30.0
        det.update(t, 0.35, 0.05)
        self.assertIsNone(det.state["left"]["since"])

    def test_natural_blink_is_ignored(self):
        det = self._make_detector()
        t = 1.0
        clicks = []
        for _ in range(10):
            t += 1.0 / 30.0
            ev = det.update(t, 0.90, 0.88)
            clicks.extend(side for side, _ in ev if side in ("left", "right"))
        self.assertEqual(clicks, [])

    def test_secondary_wink_stuck_since_guard(self):
        det = self._make_detector()
        # Start a secondary (right) wink on frame 1
        self.assertEqual(det.update(1.00, 0.05, 0.80), [])
        # Other eye rises above other_max (0.40) while (me - other) = 0.25 >= 0.14.
        # This must reset st["since"] instead of letting it silently age past long_hold.
        self.assertEqual(det.update(1.05, 0.55, 0.80), [])
        self.assertIsNone(det.state["right"]["since"])
        # Even 0.30s later, a single clean wink frame must NOT immediately fire.
        self.assertEqual(det.update(1.35, 0.05, 0.80), [])

    def test_clear_resets_freeze_and_both_since(self):
        det = self._make_detector()
        det.update(2.0, 0.80, 0.80)
        self.assertTrue(det.frozen(2.05))
        self.assertIsNotNone(det.both_since)

        det.clear()
        self.assertFalse(det.frozen(2.05))
        self.assertIsNone(det.both_since)
        self.assertIsNone(det.state["left"]["since"])
        self.assertIsNone(det.state["right"]["since"])

    def test_relaxed_ir_open_eyes_never_stick_frozen_and_pause_rearms(self):
        prof = copy.deepcopy(DEFAULT_WINK)
        prof["left"]["close"] = 0.40
        prof["right"]["close"] = 0.38
        det = WinkDetector(prof, long_hold=0.18, min_frames=2)

        # Relaxed / downward-looking open eyes in IR (0.34-0.42) must NOT freeze cursor
        for i in range(20):
            t = 1.0 + i * 0.033
            det.update(t, 0.40, 0.34)
            self.assertFalse(det.frozen(t))

        # Deliberate soft left wink (below 0.50 freeze_thr, above calibrated 0.40) DOES freeze aim
        det.update(2.0, 0.44, 0.12)
        self.assertTrue(det.frozen(2.0))

        # Slightly droopy non-wink/non-pause eyes (>=0.50, <0.55 min) cap freeze at 0.45s
        det.clear()
        det.update(3.0, 0.52, 0.48)
        self.assertTrue(det.frozen(3.05))
        for i in range(1, 25):
            t = 3.0 + i * 0.033
            det.update(t, 0.52, 0.48)
        self.assertFalse(det.frozen(3.0 + 24 * 0.033))

        # Pause re-arms reliably when eyes open back to relaxed IR level (~0.40)
        det.clear()
        det.update(5.0, 0.80, 0.80)
        ev = det.update(6.3, 0.80, 0.80)
        self.assertEqual(ev, [("toggle_pause", False)])
        self.assertFalse(det.pause_armed)
        det.update(6.5, 0.40, 0.38)
        self.assertTrue(det.pause_armed)


class OneEuroTests(unittest.TestCase):
    def test_resolution_independence(self):
        f_1080 = OneEuro(min_cutoff=0.4, beta=2.8, scale=math.hypot(1920, 1080), speed_floor=0.015)
        f_4k = OneEuro(min_cutoff=0.4, beta=2.8, scale=math.hypot(3840, 2160), speed_floor=0.015)

        t = 0.0
        for step in range(40):
            t += 1.0 / 30.0
            # Normalized trajectory in [0, 1] x [0, 1]
            norm_pt = np.array([0.2 + 0.6 * (step >= 10), 0.5 + 0.01 * math.sin(step)])
            y1 = f_1080(norm_pt * np.array([1920.0, 1080.0]), t)
            y2 = f_4k(norm_pt * np.array([3840.0, 2160.0]), t)
            np.testing.assert_allclose(y1 * 2.0, y2, rtol=1e-6, atol=1e-6)

    def test_speed_floor_keeps_resting_tremor_calm(self):
        diag = math.hypot(1920, 1080)
        filt = OneEuro(min_cutoff=0.35, beta=2.8, scale=diag, speed_floor=0.015)
        t = 0.0
        outs = []
        for i in range(60):
            t += 1.0 / 30.0
            # Tiny +-12 px high-frequency tremor around center
            raw = np.array([960.0 + (12.0 if i % 2 == 0 else -12.0), 540.0])
            outs.append(filt(raw, t)[0])
        # After warm-up, output jitter should be strongly attenuated
        self.assertLess(np.std(outs[15:]), 2.5)


class CursorEngineTests(unittest.TestCase):
    def test_tremor_damping_vs_fast_step_reachability(self):
        eng = CursorEngine(1920, 1080, _LinearMapper(1920, 1080), smoothing=0.6)
        t = 0.0
        # 1) Resting tremor (+-15 px alternating at 30 fps)
        tremor_x = []
        for i in range(45):
            t += 1.0 / 30.0
            dx = 15.0 if i % 2 == 0 else -15.0
            pos = eng.update(t, [dx, 0.0, 0.0, 0.0])
            tremor_x.append(pos[0])
        self.assertLess(max(tremor_x[10:]) - min(tremor_x[10:]), 3.0)

        # 2) Fast 600 px step should reach >85% within 0.6s (18 frames)
        start_x = eng.pos[0]
        target_x = eng.centre[0] + 600.0
        for _ in range(18):
            t += 1.0 / 30.0
            eng.update(t, [600.0, 0.0, 0.0, 0.0])
        progress = (eng.pos[0] - start_x) / (target_x - start_x)
        self.assertGreater(progress, 0.85)

    def test_recenter_uses_fresh_feats_and_clears_history(self):
        eng = CursorEngine(1920, 1080, _LinearMapper(1920, 1080))
        eng.update(1.0, [200.0, -100.0, 0.1, 0.1])
        self.assertEqual(len(eng.hist), 1)

        fresh = np.array([-150.0, 80.0, 0.0, 0.0])
        eng.recenter(fresh)

        np.testing.assert_allclose(eng._feats, fresh)
        np.testing.assert_allclose(eng.predict(fresh), eng.centre)
        np.testing.assert_allclose(eng.pos, eng.centre)
        np.testing.assert_allclose(eng.bubble, eng.centre)
        self.assertEqual(len(eng.hist), 0)
        self.assertIsNone(eng.filt.x)

    def test_release_resets_filter_syncs_bubble_and_seeds_hist(self):
        eng = CursorEngine(1920, 1080, _LinearMapper(1920, 1080))
        eng.update(1.0, [300.0, 100.0, 0.2, 0.2])
        eng.pos[:] = [400.0, 300.0]
        eng.bubble[:] = [900.0, 500.0]

        eng.release(5.0)

        self.assertIsNone(eng._feats)
        self.assertEqual(eng.last_t, 5.0)
        self.assertIsNone(eng.filt.x)
        np.testing.assert_allclose(eng.bubble, [400.0, 300.0])
        self.assertEqual(len(eng.hist), 1)
        self.assertEqual(eng.hist[0][0], 5.0)
        np.testing.assert_allclose(eng.hist[0][1], [400.0, 300.0])

    def test_rewind_handles_normal_empty_and_old_hist(self):
        eng = CursorEngine(1920, 1080, _LinearMapper(1920, 1080))
        # Empty hist: no-op
        eng.pos[:] = [123.0, 456.0]
        eng.rewind(1.0)
        np.testing.assert_allclose(eng.pos, [123.0, 456.0])

        # Normal hist
        eng.hist.append((1.0, np.array([100.0, 200.0])))
        eng.hist.append((1.1, np.array([150.0, 250.0])))
        eng.hist.append((1.2, np.array([200.0, 300.0])))
        eng.rewind(1.08)
        np.testing.assert_allclose(eng.pos, [150.0, 250.0])
        np.testing.assert_allclose(eng.bubble, [150.0, 250.0])

        # Old hist (t_back newer than all entries) falls back to latest entry
        eng.pos[:] = [999.0, 999.0]
        eng.rewind(2.0)
        np.testing.assert_allclose(eng.pos, [200.0, 300.0])


class MiscTrackingTests(unittest.TestCase):
    def test_eye_openness_geometry(self):
        pix = np.zeros((478, 2), dtype=np.float32)
        # EYE_R open (width 40, lid gap 12 -> ratio 0.30 -> openness 1.0)
        pix[EYE_R[0]] = [100.0, 100.0]
        pix[EYE_R[1]] = [140.0, 100.0]
        pix[EYE_R_LIDS[0]] = [120.0, 94.0]
        pix[EYE_R_LIDS[1]] = [120.0, 106.0]
        # EYE_L closed (width 40, lid gap 2 -> ratio 0.05 -> openness 0.0)
        pix[EYE_L[0]] = [200.0, 100.0]
        pix[EYE_L[1]] = [240.0, 100.0]
        pix[EYE_L_LIDS[0]] = [220.0, 99.0]
        pix[EYE_L_LIDS[1]] = [220.0, 101.0]

        self.assertEqual(FaceTracker.eye_openness(pix, EYE_R, EYE_R_LIDS), 1.0)
        self.assertEqual(FaceTracker.eye_openness(pix, EYE_L, EYE_L_LIDS), 0.0)

    def test_keymap_esc_only_and_defaults(self):
        self.assertEqual(KEYMAP, {27: "quit"})
        args = parse_args([])
        self.assertEqual(args.whisper_model, "base.en")
        self.assertEqual(args.dictation_gap, 0.75)
        self.assertEqual(args.long_hold, 0.14)
        self.assertEqual(args.drag_hold, 0.40)
        self.assertEqual(args.cam_width, 640)
        self.assertEqual(args.cam_height, 480)
        self.assertFalse(args.no_eye_drag)
        self.assertFalse(hasattr(args, "control"))
        self.assertFalse(hasattr(args, "speed"))
        self.assertFalse(hasattr(args, "deadzone"))
        self.assertFalse(hasattr(args, "night_mode"))
        self.assertFalse(hasattr(args, "mouth_drag"))
        self.assertFalse(hasattr(pilot, "MouthDrag"))


class EyeDragTests(unittest.TestCase):
    def _make_detector(self, **kwargs):
        return WinkDetector(copy.deepcopy(DEFAULT_WINK), long_hold=0.18, drag_hold=0.50,
                              min_frames=2, **kwargs)

    def test_secondary_short_hold_right_clicks_on_clean_release(self):
        det = self._make_detector()
        # Hold secondary (right) eye past long_hold (0.18s) but below drag_hold (0.55s)
        self.assertEqual(det.update(1.00, 0.05, 0.85), [])
        self.assertEqual(det.update(1.22, 0.05, 0.85), [])   # armed, not fired yet
        self.assertTrue(det.state["right"]["armed_click"])
        # Clean reopen fires right-click
        self.assertEqual(det.update(1.26, 0.05, 0.05), [("right", True)])
        self.assertFalse(det.is_eye_dragging)

    def test_secondary_armed_right_click_cancelled_when_both_eyes_close(self):
        det = self._make_detector()
        det.update(1.00, 0.05, 0.85)
        det.update(1.22, 0.05, 0.85)
        self.assertTrue(det.state["right"]["armed_click"])
        # Closing primary eye too must cancel rather than right-clicking
        self.assertEqual(det.update(1.26, 0.80, 0.85), [])
        self.assertFalse(det.state["right"]["armed_click"])

    def test_secondary_long_hold_starts_drag_unfreezes_and_resists_open_eye_blinks(self):
        det = self._make_detector()
        t = 1.00
        det.update(t, 0.05, 0.85)
        self.assertTrue(det.frozen(t))
        t = 1.25
        self.assertEqual(det.update(t, 0.05, 0.85), [])  # still < 0.55s
        t = 1.56
        ev = det.update(t, 0.05, 0.85)
        self.assertEqual(ev, [("drag_start", True)])
        self.assertTrue(det.is_eye_dragging)
        self.assertFalse(det.frozen(t))                  # unfreezes immediately on drag start

        # Natural blink on open primary eye (bl) briefly freezes cursor without dropping drag or clicking
        for step in range(1, 9):
            t += 0.03
            ev = det.update(t, 0.85, 0.85)
            self.assertEqual(ev, [])
            self.assertTrue(det.is_eye_dragging)
            self.assertTrue(det.frozen(t))

        # Reopen secondary eye -> freezes on first open-confirm frames, drops on drag_open_frames (3)
        t += 0.03
        self.assertEqual(det.update(t, 0.05, 0.05), [])
        self.assertTrue(det.is_eye_dragging)
        self.assertTrue(det.frozen(t))
        t += 0.03
        self.assertEqual(det.update(t, 0.05, 0.05), [])
        self.assertTrue(det.is_eye_dragging)
        t += 0.03
        self.assertEqual(det.update(t, 0.05, 0.05), [("drag_end", True)])
        self.assertFalse(det.is_eye_dragging)
        self.assertTrue(det.frozen(t))                   # settles after drop

    def test_both_eyes_closed_during_drag_still_triggers_pause(self):
        det = self._make_detector(pause_hold=0.5)
        det.update(1.00, 0.05, 0.85)
        self.assertEqual(det.update(1.60, 0.05, 0.85), [("drag_start", True)])
        self.assertEqual(det.update(1.70, 0.85, 0.85), [])
        ev = det.update(2.25, 0.85, 0.85)
        self.assertEqual(ev, [("toggle_pause", False)])

    def test_clear_keep_pause_preserves_unpause_timer(self):
        det = self._make_detector(pause_hold=1.2)
        det.pause_armed = True
        det.update(10.0, 0.85, 0.85)
        self.assertEqual(det.both_since, 10.0)
        det.clear(keep_pause=True)
        self.assertEqual(det.both_since, 10.0)
        self.assertEqual(det.update(11.3, 0.85, 0.85), [("toggle_pause", False)])

    def test_no_right_click_and_no_eye_drag_are_independent(self):
        # --no-right-click: right click suppressed, eye drag still works
        det_drag_only = self._make_detector(right_click_enabled=False, eye_drag_enabled=True)
        det_drag_only.update(1.00, 0.05, 0.85)
        det_drag_only.update(1.22, 0.05, 0.85)
        self.assertEqual(det_drag_only.update(1.26, 0.05, 0.05), [])
        det_drag_only.update(2.00, 0.05, 0.85)
        self.assertEqual(det_drag_only.update(2.60, 0.05, 0.85), [("drag_start", True)])

        # --no-eye-drag: right click fires immediately at long_hold, drag never starts
        det_click_only = self._make_detector(right_click_enabled=True, eye_drag_enabled=False)
        det_click_only.update(1.00, 0.05, 0.85)
        self.assertEqual(det_click_only.update(1.22, 0.05, 0.85), [("right", True)])
        self.assertEqual(det_click_only.update(1.65, 0.05, 0.85), [])
        self.assertFalse(det_click_only.is_eye_dragging)

    def test_cursor_engine_begin_and_end_drag_offset(self):
        eng = CursorEngine(1920, 1080, _LinearMapper(1920, 1080), gain=1.5)
        eng.pos[:] = [700.0, 500.0]
        squinted_feats = [20.0, -10.0, 0.0, 0.0]
        eng.begin_drag(2.0, squinted_feats)
        np.testing.assert_allclose(eng.predict(squinted_feats), [700.0, 500.0])

        eng.end_drag(3.0)
        np.testing.assert_allclose(eng.drag_offset, [0.0, 0.0])

    def test_secondary_drag_survives_wobble_and_open_eye_squint(self):
        det = WinkDetector(copy.deepcopy(DEFAULT_WINK), long_hold=0.18, drag_hold=0.45, min_frames=2)
        t = 1.00
        det.update(t, 0.05, 0.85)
        # Wobble dip (peak 0.85 -> 0.55) + 1 marginal frame must NOT drop drag or misfire right click
        det.update(1.20, 0.05, 0.55)
        det.update(1.30, 0.25, 0.42)
        det.update(1.40, 0.05, 0.78)
        ev = det.update(1.50, 0.05, 0.80)
        self.assertEqual(ev, [("drag_start", True)])
        self.assertTrue(det.is_eye_dragging)
        # Mild squinting on left eye (bl=0.42 < 0.55) must keep drag unfrozen; full blink (bl=0.85) freezes
        det.update(1.55, 0.42, 0.80)
        self.assertFalse(det.frozen(1.55))
        det.update(1.60, 0.85, 0.80)
        self.assertTrue(det.frozen(1.60))

    def test_load_profile_returns_empty_when_missing(self):
        with TemporaryDirectory() as tmp:
            with patch.object(pilot, "PROFILE_PATH", Path(tmp) / "missing.json"):
                self.assertEqual(pilot.load_profile(2496, 1664), {})

    def test_load_profile_rescales_points_when_screen_changes(self):
        saved = {
            "F": [[0.0, 0.0, 0.0, 0.0]] * 9,
            "P": [[960, 540], [1920, 1080]],
            "wink": copy.deepcopy(DEFAULT_WINK),
            "screen": [1920, 1080],
        }
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "profile.json"
            p.write_text(json.dumps(saved), encoding="utf-8")
            with patch.object(pilot, "PROFILE_PATH", p):
                loaded = pilot.load_profile(2496, 1664)
        self.assertEqual(loaded["screen"], [2496, 1664])
        self.assertEqual(loaded["P"], [[1248.0, 832.0], [2496.0, 1664.0]])

    def test_fullscreen_and_preview_bring_windows_to_front(self):
        front_calls = []
        with patch.object(pilot.cv2, "namedWindow"), \
             patch.object(pilot.cv2, "setWindowProperty"), \
             patch.object(pilot.cv2, "imshow"), \
             patch.object(pilot.cv2, "waitKey", return_value=255), \
             patch.object(pilot.cv2, "getWindowProperty", return_value=1.0), \
             patch.object(pilot.cv2, "moveWindow"), \
             patch.object(pilot, "bring_window_to_front", side_effect=lambda t, topmost=True: front_calls.append((t, topmost))):
            fs = pilot.Fullscreen(800, 600)
            fs.show(fs.blank())
            fs.show(fs.blank())
            pv = pilot.Preview(width=320, screen=(1920, 1080))
            pv.show(np.zeros((240, 320, 3), dtype=np.uint8))
            pv.show(np.zeros((240, 320, 3), dtype=np.uint8))

        self.assertEqual(front_calls, [
            (pilot.Fullscreen.NAME, True),
            (pilot.Fullscreen.NAME, True),
            (pilot.Preview.NAME, False),
        ])


class SmoothCursorUpgradeTests(unittest.TestCase):
    def test_one_euro_clamps_large_dt_gaps(self):
        filt = OneEuro(min_cutoff=0.35, beta=2.8, scale=2202.9, speed_floor=0.015)
        filt(np.array([500.0, 500.0]), 1.0)
        # 5-second hiccup must NOT jump straight to raw target (alpha would be ~1.0 without dt cap)
        out = filt(np.array([900.0, 500.0]), 6.0)
        self.assertLess(out[0], 850.0)
        self.assertGreater(out[0], 500.0)

    def test_cursor_engine_rejects_single_frame_spike_and_passes_real_sweep(self):
        eng = CursorEngine(1920, 1080, _LinearMapper(1920, 1080), smoothing=0.6)
        eng.update(1.00, [0.0, 0.0, 0.0, 0.0])
        before = eng.pos[0]
        # Single-frame 900 px landmark glitch (> 0.22 * diag) must be held back
        eng.update(1.033, [900.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(eng.pos[0], before, delta=1.0)
        # Snapping right back leaves zero spike displacement
        eng.update(1.066, [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(eng.pos[0], before, delta=1.0)
        # Two consecutive frames at the new spot confirm a real fast move
        eng.update(1.099, [900.0, 0.0, 0.0, 0.0])
        eng.update(1.132, [900.0, 0.0, 0.0, 0.0])
        self.assertGreater(eng.pos[0], before + 5.0)

    def test_cursor_engine_step_interpolates_smoothly_and_rewind_caps_distance(self):
        eng = CursorEngine(1920, 1080, _LinearMapper(1920, 1080), smoothing=0.4)
        eng.update(1.000, [0.0, 0.0, 0.0, 0.0])
        eng.update(1.033, [300.0, 0.0, 0.0, 0.0])
        p_cam = eng.pos[0]
        # Three 120 Hz display steps smoothly advance toward target without new camera frames
        for k in range(1, 4):
            eng.step(1.033 + k * (1.0 / 120.0))
        self.assertGreater(eng.pos[0], p_cam)

        # Capped rewind never yanks cursor more than max_dist
        eng.hist.clear()
        eng.hist.append((1.0, np.array([100.0, 100.0])))
        eng.pos[:] = [400.0, 100.0]
        eng.rewind(1.0, max_dist=35.0)
        np.testing.assert_allclose(eng.pos, [365.0, 100.0])

    def test_deadband_default_is_smooth(self):
        self.assertEqual(parse_args([]).deadband, 1.5)


if __name__ == "__main__":
    unittest.main()
