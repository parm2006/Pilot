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
                         compile_command, load_commands, parse_combo)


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
            "switch cursor mode": "control",
            "change tracking input": "input",
            "pause pilot": "pause_pilot",
            "resume pilot": "resume_pilot",
            "pause listener": "pause_listener",
            "resume listener": "resume_listener",
            "stop": "stop_all",
            "stop pilot": "stop_all",
            "stop listener": "stop_all",
            "quit pilot": "stop_all",
        }.items():
            with self.subTest(phrase=phrase):
                result = Router(table).route(phrase)
                self.assertEqual(actuator.do(result.command), action)
                actuator.pg.hotkey.assert_not_called()

    def test_control_plus_every_letter_and_spoken_letter_names(self):
        for letter in "abcdefghijklmnopqrstuvwxyz":
            self.assertEqual(parse_combo(f"control {letter}"), ["ctrl", letter])
        for phrase, letter in {"control see": "c", "control vee": "v", "ctrl double you": "w"}.items():
            self.assertEqual(parse_combo(phrase), ["ctrl", letter])

    def test_complicated_shortcuts_are_rejected_without_fuzzy_matching(self):
        router = Router({})
        router.fuzzy = Mock()
        for phrase in ("control shift t", "control alt delete", "control one", "control page up", "alt tab"):
            self.assertIsNone(parse_combo(phrase))
            self.assertIsNone(router.route(phrase))
        router.fuzzy.assert_not_called()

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


if __name__ == "__main__":
    unittest.main()
