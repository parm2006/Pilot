import io
import json
import os
import queue
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from pilot_voice import (Actuator, Router, VoiceEngine, VoiceSystem,
                         compile_command, load_commands, parse_combo, parse_press_key)


class VoiceLoggingTests(unittest.TestCase):
    def setUp(self):
        table = {
            "copy": compile_command("copy", {"keys": "ctrl+c"}),
            "resume listener": compile_command("resume listener", {"builtin": "resume_listener"}),
        }
        self.events = queue.Queue()
        self.engine = VoiceEngine(Router(table), self.events)
        self.engine._transcribe = Mock(return_value="something unrelated")
        self.addCleanup(self.engine.stop)

    def utterance(self, text, paused=False):
        output = io.StringIO()
        with redirect_stdout(output):
            self.engine._on_utterance({"text": text}, b"audio", paused)
        return output.getvalue()

    def test_exact_command_keeps_fast_path(self):
        output = self.utterance("copy")
        self.assertIn("command guess: 'copy'", output)
        self.assertIn("(exact)", output)
        self.engine._transcribe.assert_not_called()
        self.assertEqual(self.events.get_nowait()[1].command.phrase, "copy")

    def test_verbose_logs_free_transcript_for_exact_command(self):
        self.engine.verbose = True
        self.engine._transcribe.return_value = "copy that"
        output = self.utterance("copy")
        self.assertIn("transcript: 'copy that'", output)
        self.engine._transcribe.assert_called_once()
        self.assertEqual(self.events.qsize(), 1)

    def test_unknown_and_empty_grammar_results_are_transcribed(self):
        for text in ("[unk]", ""):
            with self.subTest(text=text):
                self.engine._transcribe.reset_mock()
                output = self.utterance(text)
                self.assertIn("transcript: 'something unrelated'", output)
                self.assertIn("no match", output)
                self.engine._transcribe.assert_called_once()
                self.assertTrue(self.events.empty())

    def test_empty_free_transcript_is_visible(self):
        self.engine._transcribe.return_value = ""
        self.assertIn("<no words recognized>", self.utterance(""))
        self.assertTrue(self.events.empty())

    def test_empty_grammar_can_still_resolve_a_transcribed_command(self):
        self.engine._transcribe.return_value = "copy"
        self.utterance("")
        self.assertEqual(self.events.get_nowait()[1].command.phrase, "copy")

    def test_paused_listener_does_not_transcribe_or_run_normal_commands(self):
        self.engine.verbose = True
        self.assertIn("listener paused", self.utterance("copy", paused=True))
        self.engine._transcribe.assert_not_called()
        self.assertTrue(self.events.empty())

    def test_paused_listener_still_accepts_resume(self):
        self.utterance("resume listener", paused=True)
        self.assertEqual(self.events.get_nowait()[1].command.builtin, "resume_listener")
        self.engine._transcribe.assert_not_called()

    def test_spoken_pilot_controls_use_builtin_actions(self):
        table, _, errors = load_commands(Path(__file__).resolve().parents[1] / "commands.json")
        self.assertEqual(errors, [])
        actuator = Actuator(Mock(), dry=True)
        for phrase, action in {
            "center cursor": "recenter",
            "recalibrate": "recal",
            "calibrate clicks": "wink",
            "change tracking input": "input",
            "pause pilot": "pause_pilot",
            "pause cursor": "pause_pilot",
            "resume pilot": "resume_pilot",
            "start pilot": "resume_pilot",
            "resume cursor": "resume_pilot",
            "unpause": "resume_pilot",
            "wake pilot": "resume_pilot",
            "pause listener": "pause_listener",
            "resume listener": "resume_listener",
            "stop listener": "pause_listener",
            "stop pilot": "stop_all",
            "quit pilot": "stop_all",
            "hold click": "mouse_down",
            "drop click": "mouse_up",
            "swap eyes": "swap_eyes",
        }.items():
            with self.subTest(phrase=phrase):
                result = Router(table).route(phrase)
                self.assertEqual(actuator.do(result.command), action)
                actuator.pg.hotkey.assert_not_called()

        for phrase, expected_keys in (("back", ["alt", "left"]), ("forward", ["alt", "right"])):
            with self.subTest(phrase=phrase):
                result = Router(table).route(phrase)
                self.assertIsNotNone(result)
                self.assertEqual(result.command.keys, [expected_keys])

    def test_control_plus_every_letter_and_spoken_letter_names(self):
        for letter in "abcdefghijklmnopqrstuvwxyz":
            self.assertEqual(parse_combo(f"control {letter}"), ["ctrl", letter])
        for phrase, letter in {"control see": "c", "control vee": "v", "ctrl double you": "w"}.items():
            self.assertEqual(parse_combo(phrase), ["ctrl", letter])

    def test_multi_modifier_combos_up_to_five_keys_in_any_order(self):
        cases = {
            "control shift t": ["ctrl", "shift", "t"],
            "windows shift s": ["win", "shift", "s"],
            "alt shift double you": ["alt", "shift", "w"],
            "control shift alt windows c": ["ctrl", "shift", "alt", "win", "c"],
            "shift alt windows control see": ["shift", "alt", "win", "ctrl", "c"],
            "option control shift ex": ["alt", "ctrl", "shift", "x"],
        }
        for phrase, expected in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_combo(phrase), expected)
                resolved = Router({}).route(phrase)
                self.assertIsNotNone(resolved)
                self.assertEqual(resolved.how, "combo")
                pg = Mock()
                Actuator(pg).do(resolved.command)
                pg.hotkey.assert_called_once_with(*expected, interval=0.0)

    def test_complicated_shortcuts_are_rejected_without_fuzzy_matching(self):
        router = Router({})
        router.fuzzy = Mock()
        for phrase in (
            "control control c", "control ctrl v", "control shift",
            "control alt delete", "control boguskey", "press nonexistentkey",
        ):
            self.assertIsNone(parse_combo(phrase))
            self.assertIsNone(parse_press_key(phrase))
            self.assertIsNone(router.route(phrase))
        router.fuzzy.assert_not_called()

    def test_full_keyboard_keys_press_and_non_letter_combos(self):
        table, _, errors = load_commands(Path(__file__).resolve().parents[1] / "commands.json")
        self.assertEqual(errors, [])
        router = Router(table)
        # Vosk two-word splits for backspace / backslash + full punctuation & function keys
        for phrase, expected_key in {
            "backspace": ["backspace"],
            "back space": ["backspace"],
            "backslash": ["\\"],
            "back slash": ["\\"],
            "slash": ["/"],
            "caps lock": ["capslock"],
            "num lock": ["numlock"],
            "scroll lock": ["scrolllock"],
            "print screen": ["printscreen"],
            "insert": ["insert"],
            "f one": ["f1"],
            "f twelve": ["f12"],
            "press a": ["a"],
            "press seven": ["7"],
            "press back slash": ["\\"],
            "press back space": ["backspace"],
            "press f five": ["f5"],
            "press shift": ["shift"],
            "control back slash": ["ctrl", "\\"],
            "control back space": ["ctrl", "backspace"],
            "alt f four": ["alt", "f4"],
            "windows one": ["win", "1"],
            "control shift enter": ["ctrl", "shift", "enter"],
        }.items():
            with self.subTest(phrase=phrase):
                res = router.route(phrase)
                self.assertIsNotNone(res)
                self.assertEqual(res.command.keys, [expected_key])

        # Shifted symbols resolve to literal Unicode text actions
        for phrase, ch in {
            "tilde": "~", "exclamation mark": "!", "at sign": "@", "hashtag": "#",
            "dollar sign": "$", "percent sign": "%", "caret": "^", "ampersand": "&",
            "asterisk": "*", "open paren": "(", "close paren": ")", "underscore": "_",
            "plus sign": "+", "open brace": "{", "close brace": "}", "pipe": "|",
            "colon": ":", "double quote": "\"", "less than": "<", "greater than": ">",
            "question mark": "?",
        }.items():
            with self.subTest(symbol=phrase):
                res = router.route(phrase)
                self.assertIsNotNone(res)
                self.assertEqual(res.command.action.get("text"), ch)

    def test_control_c_runs_without_a_free_transcription_or_ollama(self):
        self.utterance("control see")
        self.engine._transcribe.assert_not_called()
        _, result = self.events.get_nowait()
        self.assertEqual(result.how, "combo")
        pg = Mock()
        Actuator(pg).do(result.command)
        pg.hotkey.assert_called_once_with("ctrl", "c", interval=0.0)

    def test_control_letters_are_in_active_grammar_but_not_paused_grammar(self):
        self.assertIn("control c", json.loads(self.engine._grammar()))
        self.assertNotIn("control c", json.loads(self.engine._grammar(only_control=True)))

    def test_resume_listener_is_suppressed_on_fast_path_when_not_paused(self):
        output = self.utterance("resume listener", paused=False)
        self.assertIn("no match", output)
        self.assertTrue(self.events.empty())

    def test_load_commands_skips_empty_and_punctuation_only_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "commands.json"
            cfg.write_text(json.dumps({
                "commands": {
                    "copy": {"keys": "ctrl+c", "aliases": ["", "   ", "!!!", "copy that"]}
                }
            }), encoding="utf-8")
            table, _, problems = load_commands(cfg)
            self.assertEqual(problems, [])
            self.assertNotIn("", table)
            self.assertIn("copy", table)
            self.assertIn("copy that", table)

    def test_router_fuzzy_handles_concurrent_reload_and_zero_fuzzy_commands(self):
        cmd = compile_command("copy", {"keys": "ctrl+c"})
        table = {"copy": cmd}

        class ReloadingEmbedder:
            def __init__(self):
                self.router = None

            def embed(self, texts):
                if self.router is not None:
                    self.router._index = None  # simulate concurrent set_commands()
                return np.array([[1.0, 0.0]], dtype=np.float32)

        embedder = ReloadingEmbedder()
        router = Router(table, embedder=None)
        router.embedder = embedder
        router._index = (["copy"], np.array([[1.0, 0.0]], dtype=np.float32), ["copy"])
        embedder.router = router
        res = router.fuzzy("duplicate")
        self.assertIsNotNone(res)
        self.assertEqual(res.label, "copy")

        # Zero fuzzy commands should not crash _build_index
        non_fuzzy = {"stop": compile_command("stop", {"builtin": "stop_all", "fuzzy": False})}
        router2 = Router(non_fuzzy, embedder=None)
        router2.embedder = Mock()
        router2._build_index(non_fuzzy)
        self.assertIsNone(router2._index)
        self.assertEqual(router2.index_state, "ready")

    def test_min_confidence_and_key_delay_hot_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "commands.json"
            cfg.write_text(json.dumps({
                "settings": {"minConfidence": 0.60, "keyDelayMs": 15},
                "commands": {"copy": {"keys": "ctrl+c"}}
            }), encoding="utf-8")
            system = object.__new__(VoiceSystem)
            system.cfg_path = cfg
            system._cli_min_conf = None
            system.router = Router({})
            system.engine = self.engine
            system.act = Actuator(Mock(), key_delay_ms=15)
            system._mtime = system._stat()
            system._next_poll = 0.0

            cfg.write_text(json.dumps({
                "settings": {"minConfidence": 0.78, "keyDelayMs": 25},
                "commands": {"copy": {"keys": "ctrl+c"}}
            }), encoding="utf-8")
            os.utime(cfg, (system._mtime + 5, system._mtime + 5))
            with redirect_stdout(io.StringIO()):
                system._poll_config(10.0)
            self.assertAlmostEqual(system.engine.min_conf, 0.78)
            self.assertAlmostEqual(system.act.key_delay_ms, 25.0)

            # CLI override prevents minConfidence from being overwritten
            system._cli_min_conf = 0.42
            system.engine.min_conf = 0.42
            cfg.write_text(json.dumps({
                "settings": {"minConfidence": 0.90, "keyDelayMs": 5},
                "commands": {"copy": {"keys": "ctrl+c"}}
            }), encoding="utf-8")
            os.utime(cfg, (system._mtime + 5, system._mtime + 5))
            with redirect_stdout(io.StringIO()):
                system._poll_config(20.0)
            self.assertAlmostEqual(system.engine.min_conf, 0.42)
            self.assertAlmostEqual(system.act.key_delay_ms, 5.0)

    def test_actuator_key_delay_and_run_args(self):
        pg = Mock()
        act = Actuator(pg, key_delay_ms=10)
        cmd = compile_command("copy all", {"keys": ["ctrl+a", "ctrl+c"]})
        with patch("pilot_voice.time.sleep") as sleeper:
            act.do(cmd)
        self.assertEqual(pg.hotkey.call_count, 2)
        sleeper.assert_called_once_with(0.01)

        with patch("pilot_voice.subprocess.Popen") as popen:
            act.do(compile_command("open", {"run": "notepad.exe", "args": None}))
            popen.assert_called_with(["notepad.exe"])
            act.do(compile_command("open2", {"run": "app.exe", "args": ["a b", "c"]}))
            popen.assert_called_with(["app.exe", "a b", "c"])

    def test_wrapper_stripping_and_inline_dictation_prefix(self):
        from pilot_voice import strip_command_wrappers

        table, _, errors = load_commands(Path(__file__).resolve().parents[1] / "commands.json")
        self.assertEqual(errors, [])
        router = Router(table)

        self.assertEqual(strip_command_wrappers("hey pilot copy that please"), "copy that")
        self.assertEqual(strip_command_wrappers("can you pause"), "pause")
        self.assertEqual(router.route("pilot scroll down").command.action["scroll"], -3)
        self.assertEqual(router.route("hey pilot copy that please").command.keys, [["ctrl", "c"]])
        self.assertEqual(router.route("can you pause").command.builtin, "pause_pilot")

        eng = VoiceEngine(router, queue.Queue())
        self.addCleanup(eng.stop)
        trig = eng._inline_dictation_prefix("hey pilot dictate hello world")
        self.assertEqual(trig, "dictate")
        self.assertEqual(eng._strip_trigger_prefix("hey pilot dictate hello world", trig), "hello world")

    def test_flexible_scroll_memory_volume_zoom_and_repeat(self):
        table, _, errors = load_commands(Path(__file__).resolve().parents[1] / "commands.json")
        self.assertEqual(errors, [])
        router = Router(table)

        # Exact user scenario: 2x compounding scroll memory capped at 30
        self.assertEqual(router.route("scroll down").command.action["scroll"], -3)
        self.assertEqual(router.route("pilot scroll some more").command.action["scroll"], -6)
        self.assertEqual(router.route("scroll some more").command.action["scroll"], -12)
        self.assertEqual(router.route("some more").command.action["scroll"], -24)
        self.assertEqual(router.route("some more").command.action["scroll"], -30)

        # Up little -> doubles to +2; reverse flips direction; explicit number; all the way down
        self.assertEqual(router.route("scroll up a little").command.action["scroll"], 1)
        self.assertEqual(router.route("pilot scroll some more").command.action["scroll"], 2)
        self.assertEqual(router.route("scroll the other way").command.action["scroll"], -3)
        self.assertEqual(router.route("scroll down 7").command.action["scroll"], -7)
        self.assertEqual(router.route("scroll all the way down").command.keys, [["ctrl", "end"]])

        # Stale scroll memory expires after 20s
        axis, amt, ts = router._last_scroll
        router._last_scroll = (axis, amt, ts - 25.0)
        self.assertIsNone(router.route("some more"))

        # Volume & zoom intents
        v1 = router.route("turn the volume up a little")
        self.assertEqual((v1.command.keys, v1.command.action["repeat"]), ([["volumeup"]], 2))
        v2 = router.route("volume up more")
        self.assertEqual((v2.command.keys, v2.command.action["repeat"]), ([["volumeup"]], 4))
        self.assertEqual(router.route("make it louder").command.keys, [["volumeup"]])
        z1 = router.route("zoom in a lot")
        self.assertEqual((z1.command.keys, z1.command.action["repeat"]), ([["ctrl", "="]], 3))
        z2 = router.route("zoom out 3")
        self.assertEqual((z2.command.keys, z2.command.action["repeat"]), ([["ctrl", "-"]], 3))

        # Repeated base commands & "do that again" (never replays destructive commands)
        u = router.route("undo 3 times")
        self.assertEqual((u.command.keys, u.command.action["repeat"]), ([["ctrl", "z"]], 3))
        bs = router.route("backspace twice")
        self.assertEqual((bs.command.keys, bs.command.action["repeat"]), ([["backspace"]], 2))
        self.assertEqual(router.route("do that again").command.keys, [["backspace"]])
        router.route("close window")
        router.route("stop pilot")
        self.assertEqual(router.route("do that again").command.keys, [["backspace"]])

        # Long conversational speech never triggers intent commands
        self.assertIsNone(router.route("I think we should scroll some more later when we finish reading"))

    def test_unified_center_calibrate_and_close_phonetic_matching(self):
        table, _, errors = load_commands(Path(__file__).resolve().parents[1] / "commands.json")
        self.assertEqual(errors, [])
        router = Router(table)

        # Unified center/recenter and calibrate/recalibrate
        for phrase in ("center", "recenter", "re-center", "a recenter", "center cursor", "hey pilot re-center"):
            with self.subTest(center=phrase):
                r = router.route(phrase)
                self.assertIsNotNone(r)
                self.assertEqual(r.command.builtin, "recenter")

        for phrase in ("calibrate", "recalibrate", "re-calibrate", "a calibrate", "calibrate pilot"):
            with self.subTest(cal=phrase):
                r = router.route(phrase)
                self.assertIsNotNone(r)
                self.assertEqual(r.command.builtin, "recal")

        # Close/phonetic ASR misrecognitions
        for phrase, expected in {
            "cause pilot": "pause_pilot",
            "paws pilot": "pause_pilot",
            "stock pilot": "stop_all",
            "resenter": "recenter",
            "dick tate": "dictate",
        }.items():
            with self.subTest(close=phrase):
                r = router.route(phrase)
                self.assertIsNotNone(r, f"expected close match for {phrase!r}")
                self.assertEqual(r.command.builtin, expected)

        # False-positive safety & destructive command exclusion
        for bad in (
            "so", "random pilot", "preceptor", "close windo",
            "so close window", "a close tab", "so delete", "now delete",
            "so close pilot", "well cut", "loss pilot",
            "this is a normal sentence about pilots",
        ):
            with self.subTest(reject=bad):
                self.assertIsNone(router.route(bad))


if __name__ == "__main__":
    unittest.main()
