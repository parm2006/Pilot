import copy
import importlib.util
import json
from pathlib import Path
import queue
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_spec = importlib.util.spec_from_file_location("pilot_e2e_target", _ROOT / "pilot.py")
pilot = importlib.util.module_from_spec(_spec)
sys.modules["pilot_e2e_target"] = pilot
_spec.loader.exec_module(pilot)

from pilot_apps import AppCatalog
from pilot_dictation import FRAME_BYTES, LocalWhisper, SpeechBuffer
from pilot_voice import Router, VoiceSystem, load_commands
from tests.test_hand_gate import open_hand, detection


def _make_profile(W=1920, H=1080):
    F, P = [], []
    for fx, fy, _ in pilot.CAL_POINTS:
        F.append([(fx - 0.5) * 30.0, (fy - 0.5) * 20.0, (fx - 0.5) * 0.2, (fy - 0.5) * 0.1])
        P.append([fx * (W - 1), fy * (H - 1)])
    return {"F": F, "P": P, "wink": copy.deepcopy(pilot.DEFAULT_WINK), "screen": [W, H]}


class _FakeClock:
    def __init__(self, start=100.0, step=1.0 / 30.0):
        self.t = start
        self.step = step

    def now(self):
        self.t += self.step
        return self.t


class _FakeMouse:
    def __init__(self, W=1920, H=1080):
        self.W, self.H = W, H
        self.x, self.y = W // 2, H // 2
        self.pg = Mock()
        self.actions = []

    def move(self, x, y):
        self.x, self.y = int(x), int(y)
        self.actions.append(("move", self.x, self.y))

    def click(self, button="left"):
        self.actions.append(("click", button, self.x, self.y))

    def down(self, button="left"):
        self.actions.append(("down", button, self.x, self.y))

    def up(self, button="left"):
        self.actions.append(("up", button, self.x, self.y))


class _FakePreview:
    def __init__(self, screen=None, keys=None):
        self.NAME = "Pilot"
        self.keys = list(keys or [])

    def render(self, frame, obs, hud):
        return (frame, hud.state, hud.dragging)

    def show(self, img):
        return self.keys.pop(0) if self.keys else 255


def _obs_step(yaw=0.0, pitch=0.0, bl=0.05, br=0.05):
    return ("obs", yaw, pitch, bl, br)


def _run_scripted_session(steps, extra_argv=None, with_voice=False, hand_seq=None, hook_step=None):
    """Run real pilot.run() against scripted synthetic face/voice steps."""
    W, H = 1920, 1080
    profile = _make_profile(W, H)
    mouse = _FakeMouse(W, H)
    frame_img = np.zeros((24, 32, 3), dtype=np.uint8)
    clock = _FakeClock()

    idx = {"i": 0}
    ctl_ref = {}
    voice_ref = {}

    class _FakeCam:
        def read(self):
            i = idx["i"]
            if i >= len(steps):
                return (False, None)
            st = steps[i]
            return (False, None) if st is None else (True, frame_img)

        def release(self):
            pass

    class _FakeTracker:
        def __init__(self, model_path):
            self.swap_eyes = False

        def process(self, frame, t):
            i = idx["i"]
            idx["i"] += 1
            if i >= len(steps) or steps[i] is None:
                return None
            _, yaw, pitch, bl, br = steps[i]
            obs = pilot.Obs(
                t=t, yaw=yaw, pitch=pitch, gaze=np.zeros(2), gaze_fresh=True,
                blink_l=bl, blink_r=br, jaw=0.0, pts=np.zeros((478, 2), dtype=np.float32),
            )
            if hook_step is not None and i in hook_step:
                hook_step[i](voice_ref.get("vs"), ctl_ref.get("ctl"), mouse)
            return obs

    def _capture_hotkeys(ctl):
        ctl_ref["ctl"] = ctl
        return None

    preview = _FakePreview(keys=[255] * max(0, len(steps) - 1) + [27])
    argv = list(extra_argv or [])
    if not with_voice:
        argv.append("--no-voice")
    else:
        argv.extend(["--embed-backend", "none", "--hand-every", "1"])

    hand_idx = {"i": 0}
    hand_lm = Mock()

    def _detect_hand(mp_img, ts):
        k = hand_idx["i"]
        hand_idx["i"] += 1
        show_palm = hand_seq[k] if (hand_seq and k < len(hand_seq)) else False
        if show_palm:
            img, world, side, _ = detection(open_hand(), "Left")
            return SimpleNamespace(hand_landmarks=[img], hand_world_landmarks=[world], handedness=[side])
        return SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])

    hand_lm.detect_for_video.side_effect = _detect_hand

    orig_vs = pilot.VoiceSystem

    def _make_vs(args, m, script_dir):
        vs = orig_vs(args, m, script_dir)
        vs.start = lambda: None
        vs.engine._dirty_gen = vs.engine._built_gen
        vs.engine._build = lambda *a, **kw: setattr(vs.engine, "_built_gen", vs.engine._dirty_gen)
        vs.engine._reset = Mock()
        vs.engine._transcribe = Mock(return_value="")
        voice_ref["vs"] = vs
        return vs

    with patch.object(pilot, "check_platform"), \
         patch.object(pilot, "migrate_settings"), \
         patch.object(pilot, "Mouse", return_value=mouse), \
         patch.object(pilot, "ensure_model", return_value=_ROOT / "face_landmarker.task"), \
         patch.object(pilot, "open_camera", return_value=_FakeCam()), \
         patch.object(pilot, "FaceTracker", _FakeTracker), \
         patch.object(pilot, "start_hotkeys", side_effect=_capture_hotkeys), \
         patch.object(pilot, "load_profile", return_value=profile), \
         patch.object(pilot, "Preview", return_value=preview), \
         patch.object(pilot, "beep"), \
         patch.object(pilot.time, "perf_counter", side_effect=clock.now), \
         patch.object(pilot.cv2, "destroyAllWindows"), \
         patch("pilot_voice.HandGate._make_landmarker", return_value=hand_lm), \
         patch.object(pilot, "VoiceSystem", side_effect=_make_vs):
        pilot.run(pilot.parse_args(argv))

    return mouse


class EndToEndPilotTests(unittest.TestCase):
    def test_head_movement_natural_blink_and_triple_click_e2e(self):
        steps = []
        # Move head right & up over 15 frames -> cursor must move right & up
        for _ in range(15):
            steps.append(_obs_step(yaw=8.0, pitch=-4.0, bl=0.05, br=0.05))
        # Natural bilateral blink (both eyes close for 4 frames) -> 0 clicks
        for _ in range(4):
            steps.append(_obs_step(yaw=8.0, pitch=-4.0, bl=0.88, br=0.88))
        for _ in range(3):
            steps.append(_obs_step(yaw=8.0, pitch=-4.0, bl=0.05, br=0.05))
        # Deliberate 22-frame primary (left) wink -> clicks at frames 4, 11, 18
        for _ in range(22):
            steps.append(_obs_step(yaw=8.0, pitch=-4.0, bl=0.85, br=0.05))
        steps.append(_obs_step(yaw=8.0, pitch=-4.0, bl=0.05, br=0.05))

        mouse = _run_scripted_session(steps)
        moves = [a for a in mouse.actions if a[0] == "move"]
        clicks = [a for a in mouse.actions if a[0] == "click"]
        self.assertGreater(moves[-1][1], 960)
        self.assertLess(moves[-1][2], 540)
        self.assertEqual([c[1] for c in clicks], ["left", "left", "left"])

    def test_right_eye_short_right_click_and_long_drag_with_blink_resilience(self):
        steps = []
        # Aim near center
        for _ in range(6):
            steps.append(_obs_step(yaw=0.0, pitch=0.0))
        # 8 frames (~0.27s) right wink then reopen -> 1 right click, 0 drags
        for _ in range(8):
            steps.append(_obs_step(yaw=0.0, pitch=0.0, bl=0.05, br=0.85))
        for _ in range(5):
            steps.append(_obs_step(yaw=0.0, pitch=0.0))
        # 18 frames (~0.60s) right eye held -> DRAG ON (mouse down)
        for _ in range(18):
            steps.append(_obs_step(yaw=0.0, pitch=0.0, bl=0.05, br=0.85))
        # Move head right while holding right eye shut + natural blink on open left eye
        for _ in range(10):
            steps.append(_obs_step(yaw=10.0, pitch=2.0, bl=0.05, br=0.85))
        for _ in range(3):
            steps.append(_obs_step(yaw=10.0, pitch=2.0, bl=0.85, br=0.85))
        # Open right eye for 4 frames -> DRAG OFF (mouse up)
        for _ in range(4):
            steps.append(_obs_step(yaw=10.0, pitch=2.0, bl=0.05, br=0.05))

        mouse = _run_scripted_session(steps)
        right_clicks = [a for a in mouse.actions if a[:2] == ("click", "right")]
        downs = [a for a in mouse.actions if a[0] == "down"]
        ups = [a for a in mouse.actions if a[0] == "up"]
        self.assertEqual(len(right_clicks), 1)
        self.assertEqual(len(downs), 1)
        self.assertEqual(len(ups), 1)
        # Cursor actually dragged rightward before dropping
        self.assertGreater(ups[0][2], downs[0][2] + 50)

    def test_drag_always_releases_on_face_loss_and_pause(self):
        # Case A: face lost > 0.45s releases mouse button
        steps_lost = [_obs_step() for _ in range(4)] + [_obs_step(bl=0.05, br=0.85) for _ in range(18)]
        steps_lost += [None] * 18
        m_lost = _run_scripted_session(steps_lost)
        self.assertEqual(len([a for a in m_lost.actions if a[0] == "down"]), 1)
        self.assertEqual(len([a for a in m_lost.actions if a[0] == "up"]), 1)

        # Case B: both eyes held shut > 1.2s triggers pause and releases mouse button
        steps_pause = (
            [_obs_step() for _ in range(4)]
            + [_obs_step(bl=0.05, br=0.85) for _ in range(18)]
            + [_obs_step(bl=0.88, br=0.88) for _ in range(40)]
            + [_obs_step() for _ in range(2)]
        )
        m_pause = _run_scripted_session(steps_pause)
        self.assertEqual(len([a for a in m_pause.actions if a[0] == "down"]), 1)
        self.assertEqual(len([a for a in m_pause.actions if a[0] == "up"]), 1)

    def test_both_eyes_closed_pauses_and_closes_again_unpauses_hands_free(self):
        steps = []
        # 1) Move right actively
        steps.extend([_obs_step(yaw=8.0, bl=0.05, br=0.05) for _ in range(5)])
        # 2) Close both eyes >= 1.2s -> pauses cursor
        steps.extend([_obs_step(yaw=8.0, bl=0.88, br=0.88) for _ in range(42)])
        # 3) Open eyes and sweep head far left while PAUSED -> must NOT move cursor
        steps.extend([_obs_step(yaw=-12.0, bl=0.05, br=0.05) for _ in range(10)])
        # 4) Close both eyes >= 1.2s again -> unpauses cursor hands-free
        steps.extend([_obs_step(yaw=-12.0, bl=0.88, br=0.88) for _ in range(42)])
        # 5) Open eyes and move left -> cursor resumes moving leftward
        steps.extend([_obs_step(yaw=-12.0, bl=0.05, br=0.05) for _ in range(8)])

        mouse = _run_scripted_session(steps)
        moves = [a for a in mouse.actions if a[0] == "move"]
        # Should reach right side before pause (> 960), freeze during step 3, and move left after unpause (< 960)
        self.assertTrue(any(x > 1100 for _, x, _ in moves))
        self.assertLess(moves[-1][1], 850)

    def test_unpause_requires_looking_at_camera(self):
        steps = []
        # 1) Pause normally by closing both eyes >= 1.2s
        steps.extend([_obs_step(yaw=0.0, pitch=0.0, bl=0.88, br=0.88) for _ in range(42)])
        # 2) Open eyes, then close both eyes >= 1.2s while looking far away -> must STAY PAUSED
        steps.extend([_obs_step(yaw=24.0, pitch=18.0, bl=0.05, br=0.05) for _ in range(5)])
        steps.extend([_obs_step(yaw=24.0, pitch=18.0, bl=0.88, br=0.88) for _ in range(42)])
        # 3) Move head left while looking away -> still paused so cursor must NOT move left
        steps.extend([_obs_step(yaw=-10.0, pitch=0.0, bl=0.05, br=0.05) for _ in range(5)])
        # 4) Look at camera and close both eyes >= 1.2s -> UNPAUSES, then moves left
        steps.extend([_obs_step(yaw=0.0, pitch=0.0, bl=0.88, br=0.88) for _ in range(42)])
        steps.extend([_obs_step(yaw=-10.0, pitch=0.0, bl=0.05, br=0.05) for _ in range(6)])

        mouse = _run_scripted_session(steps)
        moves = [a for a in mouse.actions if a[0] == "move"]
        # Only moves after step 4 unpause (leftward < 900)
        self.assertTrue(moves)
        self.assertLess(moves[-1][1], 900)
        # Never jumped far right during step 2-3 while paused
        self.assertLessEqual(max(x for _, x, _ in moves), 1000)

    def test_dev_preview_scales_2_5x(self):
        with patch.object(pilot.cv2, "namedWindow"):
            prev = pilot.Preview(width=1200, screen=(2496, 1664))
        self.assertEqual((prev.width, prev.height), (1200, 900))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        obs = pilot.Obs(
            t=0.0, yaw=1.0, pitch=-1.0, gaze=np.zeros(2), gaze_fresh=True,
            blink_l=0.1, blink_r=0.2, jaw=0.0, pts=np.full((478, 2), 0.5, dtype=np.float32),
        )
        hud = pilot.Hud(state="TRACKING", input="head", pos=(1248, 832), screen=(2496, 1664),
                        fps=30.0, voice="VOICE: LISTENING", heard="dictate")
        rendered = prev.render(frame, obs, hud)
        self.assertEqual(rendered.shape, (900, 1200, 3))

    @patch("pilot_voice.launch_app")
    def test_integrated_voice_commands_apps_hand_mute_and_stop(self, mock_launch):
        steps = [_obs_step(yaw=5.0, pitch=0.0) for _ in range(14)]
        # Palm shown for 3 frames (mutes voice + clears autoscroll) starting at frame 8
        hand_seq = [False] * 8 + [True] * 3 + [False] * 4

        def say(phrase):
            def _act(vs, ctl, m):
                if vs.engine.muted:
                    vs.engine._step(b"\x00" * 4000)
                    return
                vs.engine._on_utterance({"text": phrase}, b"\x00" * 10000, vs.engine.paused)
            return _act

        hooks = {
            2: say("tab two"),
            3: say("control see"),
            4: say("triple click"),
            5: say("open notepad"),
            6: say("keep scrolling down"),
            7: say("center cursor"),
            10: say("open calculator"),   # muted by palm -> must NOT run!
            12: say("stop pilot"),
        }
        mouse = _run_scripted_session(steps, with_voice=True, hand_seq=hand_seq, hook_step=hooks)

        hotkeys = [c.args for c in mouse.pg.hotkey.call_args_list]
        self.assertIn(("ctrl", "2"), hotkeys)
        self.assertIn(("ctrl", "c"), hotkeys)
        mouse.pg.tripleClick.assert_called_once_with()

        # Notepad launched when unmuted; Calculator blocked while open-palm muted
        launched = [call.args[0].name for call in mock_launch.call_args_list]
        self.assertEqual(launched, ["Notepad"])

        # Center cursor snapped to center on step 7
        self.assertIn(("move", 960, 540), mouse.actions)


class DictationAndRoutingRobustnessTests(unittest.TestCase):
    def test_local_whisper_skips_transcription_on_silence(self):
        w = object.__new__(LocalWhisper)
        w.model = Mock()
        self.assertEqual(w.transcribe(bytes(32000)), "")
        w.model.transcribe.assert_not_called()

        tone = (np.sin(np.linspace(0.0, 20.0, 1600)) * 2000).astype(np.int16).tobytes()
        w.model.transcribe.return_value = ([SimpleNamespace(text=" hello world ")], None)
        self.assertEqual(w.transcribe(tone), "hello world")
        w.model.transcribe.assert_called_once()

    def test_uninstalled_open_app_does_not_fuzzy_match_open_file(self):
        table, _, errors = load_commands(_ROOT / "commands.json")
        self.assertEqual(errors, [])
        fake_embedder = Mock()
        fake_embedder.embed.return_value = np.ones((1, 4), dtype=np.float32)
        cat = AppCatalog(scan_start_menu=False, include_builtins=True)
        router = Router(table, embedder=fake_embedder, app_catalog=cat)
        router._index = (["open file"], np.ones((1, 4), dtype=np.float32), ["open file"])
        fake_embedder.embed.reset_mock()

        self.assertIsNone(router.route("open nonexistentfoobarapp"))
        fake_embedder.embed.assert_not_called()

    @patch("pilot_voice.type_text")
    @patch("pilot_voice.foreground_window", return_value=777)
    def test_end_to_end_dictation_capture_and_insertion(self, _fg, mock_type):
        from pilot_voice import VoiceEngine

        events = queue.Queue()
        engine = VoiceEngine(Router({}), events)
        self.addCleanup(engine.stop)
        engine.whisper = Mock(transcribe=Mock(return_value="testing dictation pipeline"))
        engine._dirty_gen = engine._built_gen
        engine._reset = Mock()
        engine.rec_paused = Mock(AcceptWaveform=Mock(return_value=False))

        engine.begin_dictation()
        speech = b"\x01\x00" * (FRAME_BYTES // 2)
        silence = bytes(FRAME_BYTES)
        buf = engine._dictation_buffer
        buf.vad = SimpleNamespace(is_speech=lambda f, _: f == speech)

        # Feed 10 frames of speech + 1.0s silence pause
        engine._step(speech * 10 + silence * 50)
        # Wait briefly for single-worker ThreadPoolExecutor to finish
        for _ in range(50):
            engine._poll_dictation()
            if not events.empty():
                break
            import time
            time.sleep(0.01)

        vs = object.__new__(VoiceSystem)
        vs.engine, vs.events, vs.hand = engine, events, None
        vs.act = Mock(dry=False)
        vs._poll_config = Mock()
        vs.pump(None, 0.0)

        mock_type.assert_called_once_with("testing dictation pipeline")

    def test_commands_json_coverage(self):
        table, settings, errors = load_commands(_ROOT / "commands.json")
        self.assertEqual(errors, [])
        self.assertGreaterEqual(len(table), 200)
        self.assertIn("minConfidence", settings)
        for required in (
            "copy", "paste", "undo", "comment line", "tab one", "tab two", "tab 2", "tab nine", "tab 9",
            "f 4", "incognito window", "triple click", "dictate", "dictation",
            "pause", "resume", "start", "stop pilot", "center cursor",
        ):
            self.assertIn(required, table)

    def test_cursor_and_winks_freeze_while_dictating_and_resume_cleanly(self):
        steps = [_obs_step(yaw=0.0, pitch=0.0) for _ in range(3)]
        # During steps 3..9: sweep head far right & wink left eye while DICTATING -> must NOT move or click
        for _ in range(7):
            steps.append(_obs_step(yaw=14.0, pitch=-6.0, bl=0.90, br=0.05))
        # Steps 10..14: dictation ends, head moves left -> cursor must resume moving leftward
        for _ in range(5):
            steps.append(_obs_step(yaw=-10.0, pitch=0.0, bl=0.05, br=0.05))

        def set_dictating(status):
            def _hook(vs, _ctl, _m):
                vs.engine.status = status
            return _hook

        mouse = _run_scripted_session(
            steps,
            with_voice=True,
            hook_step={3: set_dictating("DICTATING"), 10: set_dictating("LISTENING")},
        )
        clicks = [a for a in mouse.actions if a[0] == "click"]
        self.assertEqual(clicks, [])
        moves = [a for a in mouse.actions if a[0] == "move"]
        self.assertTrue(moves)
        # Never jumped far right during dictation, and moved left after resuming
        self.assertLessEqual(max(x for _, x, _ in moves), 1050)
        self.assertLess(moves[-1][1], 900)

    def test_cursor_theme_switches_pilot_mic_and_normal_modes(self):
        steps = [_obs_step(yaw=0.0, pitch=0.0) for _ in range(3)]
        steps.extend([_obs_step(yaw=10.0, pitch=0.0) for _ in range(3)])
        steps.extend([_obs_step(yaw=0.0, pitch=0.0) for _ in range(3)])

        fake_theme = Mock()

        def set_dictating(status):
            def _hook(vs, _ctl, _m):
                vs.engine.status = status
            return _hook

        with patch.object(pilot, "CursorTheme", return_value=fake_theme):
            _run_scripted_session(
                steps,
                with_voice=True,
                hook_step={2: set_dictating("DICTATING"), 5: set_dictating("LISTENING")},
            )
        modes = [c.args[0] for c in fake_theme.set_mode.call_args_list]
        self.assertEqual(modes, ["pilot", "mic", "pilot"])
        fake_theme.restore.assert_called_once()

    def test_startup_sequence_stops_spinner_before_cursor_and_preview(self):
        for with_preview in (True, False):
            with self.subTest(with_preview=with_preview):
                order = []
                W, H = 1920, 1080
                profile = _make_profile(W, H)
                mouse = _FakeMouse(W, H)
                clock = _FakeClock()

                class _FakeRing:
                    def stop(self, ok=True):
                        order.append(("ring_stop", ok))

                class _FakeTheme:
                    def set_mode(self, mode):
                        order.append(("cursor", mode))

                    def restore(self):
                        pass

                class _FakeEngine:
                    def __init__(self):
                        self.checks = 0

                    @property
                    def status(self):
                        self.checks += 1
                        return "STARTING" if self.checks <= 2 else "LISTENING"

                ctl_ref = {}

                class _FakeVS:
                    def __init__(self, args, m, d):
                        self.engine = _FakeEngine()
                        self.events = queue.Queue()

                    def start(self):
                        pass

                    def stop(self):
                        pass

                    def pump(self, frame, now):
                        if not with_preview and "ctl" in ctl_ref:
                            ctl_ref["ctl"].push("quit")
                        return []

                    def hud_line(self):
                        return ""

                    def hud_heard(self):
                        return ""

                class _SeqPreview(_FakePreview):
                    def __init__(self, screen=None):
                        order.append(("preview_open",))
                        super().__init__(screen=screen, keys=[27])

                class _FakeCam:
                    def read(self):
                        return (True, np.zeros((24, 32, 3), dtype=np.uint8))

                    def release(self):
                        pass

                class _FakeTracker:
                    def __init__(self, _m):
                        self.swap_eyes = False

                    def process(self, _f, _t):
                        return None

                argv = ["--embed-backend", "none"]
                if not with_preview:
                    argv.append("--no-preview")
                with patch.object(pilot, "check_platform"), \
                     patch.object(pilot, "migrate_settings"), \
                     patch.object(pilot, "Mouse", return_value=mouse), \
                     patch.object(pilot, "ensure_model", return_value=_ROOT / "face_landmarker.task"), \
                     patch.object(pilot, "open_camera", return_value=_FakeCam()), \
                     patch.object(pilot, "FaceTracker", _FakeTracker), \
                     patch.object(pilot, "start_hotkeys", side_effect=lambda ctl: ctl_ref.__setitem__("ctl", ctl)), \
                     patch.object(pilot, "load_profile", return_value=profile), \
                     patch.object(pilot, "Preview", _SeqPreview), \
                     patch.object(pilot, "CursorTheme", return_value=_FakeTheme()), \
                     patch.object(pilot, "VoiceSystem", _FakeVS), \
                     patch.object(pilot.time, "perf_counter", side_effect=clock.now), \
                     patch.object(pilot.time, "sleep"), \
                     patch.object(pilot.cv2, "destroyAllWindows"):
                    pilot.run(pilot.parse_args(argv), startup_ring=_FakeRing())

                expected = [("ring_stop", True), ("cursor", "pilot")]
                if with_preview:
                    expected.append(("preview_open",))
                self.assertEqual(order, expected)

    def test_voice_pause_and_resume_take_effect_immediately(self):
        steps = [_obs_step(yaw=0.0, pitch=0.0) for _ in range(3)]
        # Step 3: say 'pause pilot' and immediately swing head right for 5 frames -> must NOT move
        steps.extend([_obs_step(yaw=14.0, pitch=0.0) for _ in range(5)])
        # Step 8: say 'resume pilot' and swing head left -> must move left immediately
        steps.extend([_obs_step(yaw=-12.0, pitch=0.0) for _ in range(6)])

        def say(phrase):
            def _hook(vs, _ctl, _m):
                vs.engine._on_utterance({"text": phrase}, b"\x00" * 10000, vs.engine.paused)
            return _hook

        mouse = _run_scripted_session(
            steps,
            with_voice=True,
            hook_step={3: say("pause pilot"), 8: say("resume pilot")},
        )
        moves = [a for a in mouse.actions if a[0] == "move"]
        self.assertTrue(moves)
        # Paused immediately on step 3 so head swing right never pushed cursor past center
        self.assertLessEqual(max(x for _, x, _ in moves), 1000)
        # Resumed immediately on step 8 and moved left
        self.assertLess(moves[-1][1], 880)


class WakeListenerFunctionalTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("win"), "Windows PowerShell wake listener test")
    def test_powershell_wake_listener_functions(self):
        listener = str(_ROOT / "pilot_listener.ps1")
        script = f"""
$ErrorActionPreference = 'Stop'
$tokens = $errors = $null
[System.Management.Automation.Language.Parser]::ParseFile('{listener}', [ref]$tokens, [ref]$errors) | Out-Null
if ($errors) {{ throw ($errors -join '; ') }}
. '{listener}'
if (-not (Test-WakeResult ([pscustomobject]@{{Confidence=0.60; Text='hey pilot'}}))) {{ throw 'hey pilot 0.60 rejected' }}
if (-not (Test-WakeResult ([pscustomobject]@{{Confidence=0.62; Text='ok pilot'}}))) {{ throw 'ok pilot 0.62 rejected' }}
if (-not (Test-WakeResult ([pscustomobject]@{{Confidence=0.70; Text='start pilot'}}))) {{ throw 'start pilot 0.70 rejected' }}
if (-not (Test-WakeResult ([pscustomobject]@{{Confidence=0.80; Text='pilot'}}))) {{ throw 'pilot 0.80 rejected' }}
if (Test-WakeResult ([pscustomobject]@{{Confidence=0.70; Text='pilot'}})) {{ throw 'pilot 0.70 accepted' }}
if (Test-WakeResult ([pscustomobject]@{{Confidence=0.95; Text='autopilot'}})) {{ throw 'autopilot accepted' }}
if (Test-WakeResult ([pscustomobject]@{{Confidence=0.95; Text='copilot'}})) {{ throw 'copilot accepted' }}
if (Test-WakeResult ([pscustomobject]@{{Confidence=0.95; Text='a pilot'}})) {{ throw 'a pilot accepted' }}
if (Test-WakeResult ([pscustomobject]@{{Confidence=0.50; Text='hey pilot'}})) {{ throw 'low conf accepted' }}
if (Test-WakeResult ([pscustomobject]@{{Confidence=0.95; Text='hey pilot'; Grammar=[pscustomobject]@{{Name='BackgroundDictation'}}}})) {{ throw 'dictation grammar accepted' }}
if (-not (Test-WakeResult ([pscustomobject]@{{Confidence=0.85; Text='hey pilot'; Grammar=[pscustomobject]@{{Name='WakeCommands'}}}}))) {{ throw 'WakeCommands grammar rejected' }}
Initialize-WakeSpinner
$ev = [System.Threading.EventWaitHandle]::new($false, 'ManualReset', 'Local\\Pilot.TestSpinner.' + [guid]::NewGuid().ToString('N'))
try {{
    Start-WakeSpinner $ev
    Start-Sleep -Milliseconds 60
    $null = $ev.Set()
    Start-Sleep -Milliseconds 50
    Stop-WakeSpinner
}} finally {{
    $ev.Dispose()
}}
$m = [System.Threading.Mutex]::new($false, 'Local\\Pilot.TestWake.' + [guid]::NewGuid().ToString('N'))
try {{
    if (-not (Enter-Mutex $m 100)) {{ throw 'Enter-Mutex failed' }}
    $m.ReleaseMutex()
}} finally {{
    $m.Dispose()
}}
try {{
    $rec = Get-EnglishRecognizer
    $eng = New-WakeEngine $rec
    $eng.Dispose()
    Write-Output ('OK:' + $rec.Culture.Name)
}} catch {{
    if ($_.Exception.Message -like '*English Speech*') {{
        Write-Output 'OK:no-recognizer'
    }} else {{
        throw
    }}
}}
"""
        ps = Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
        res = subprocess.run(
            [str(ps), "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("OK:", res.stdout)


if __name__ == "__main__":
    unittest.main()
