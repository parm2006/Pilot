import importlib.util
import io
import queue
import tempfile
import unittest
from concurrent.futures import Future
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import pilot_dictation
from pilot_dictation import (DEFAULT_WHISPER_MODEL, FRAME_BYTES, LiveAgreementTracker,
                             LiveDictationBuffer, LocalWhisper, SpeechBuffer,
                             clean_dictation_text, ensure_whisper_model, strip_stop_phrase)
from pilot_voice import Router, VoiceEngine, VoiceSystem, compile_command

SPEECH = b"\x01\x00" * (FRAME_BYTES // 2)
SILENCE = bytes(FRAME_BYTES)


class SpeechBufferTests(unittest.TestCase):
    def buffer(self, gap=0.8):
        return SpeechBuffer(gap=gap, vad=SimpleNamespace(is_speech=lambda frame, _: frame == SPEECH))

    def test_arbitrary_microphone_blocks_and_pause_boundary(self):
        buffer = self.buffer()
        audio = SPEECH * 20 + SILENCE * 39
        for offset in range(0, len(audio), 4000):
            self.assertIsNone(buffer.feed(audio[offset:offset + 4000]))
        self.assertEqual(buffer.feed(SILENCE), SPEECH * 20 + SILENCE * 40)

    def test_brief_pause_does_not_cut_sentence(self):
        buffer = self.buffer()
        self.assertIsNone(buffer.feed(SPEECH * 10 + SILENCE * 20 + SPEECH * 10))
        self.assertIsNotNone(buffer.feed(SILENCE * 40))

    def test_silence_times_out_without_transcription(self):
        self.assertEqual(self.buffer().feed(SILENCE * 500), b"")

    def test_click_noise_is_not_a_dictated_phrase(self):
        self.assertEqual(self.buffer().feed(SPEECH * 2 + SILENCE * 40), b"")

    def test_invalid_pause_is_rejected(self):
        with self.assertRaises(ValueError):
            self.buffer(gap=0)


class DictationTests(unittest.TestCase):
    def setUp(self):
        self.events = queue.Queue()
        self.engine = VoiceEngine(Router({}), self.events)
        self.engine._reset = Mock()
        self.engine.whisper = Mock()
        self.addCleanup(self.engine.stop)
        self.output = io.StringIO()
        self.logging = redirect_stdout(self.output)
        self.logging.__enter__()
        self.addCleanup(self.logging.__exit__, None, None, None)

    def ready_result(self, text="Copy this paragraph. Save it."):
        self.engine._dictation_target = 123
        self.engine._dictation_future = Future()
        self.engine._dictation_future.set_result(text)
        self.engine._poll_dictation()

    def system(self, dry=False):
        system = object.__new__(VoiceSystem)
        system.engine, system.events, system.hand = self.engine, self.events, None
        system.act = Mock(dry=dry)
        system._poll_config = Mock()
        return system

    @patch("pilot_voice.foreground_window", return_value=123)
    def test_dictate_switches_mode_without_queuing_a_command(self, _):
        cmd = compile_command("dictate", {"builtin": "dictate", "fuzzy": False})
        self.engine.router.table["dictate"] = cmd
        self.engine._on_utterance({"text": "dictate"}, b"trigger audio", False)
        self.assertIsNotNone(self.engine._dictation_buffer)
        self.assertEqual(self.engine.status, "DICTATING")
        self.assertTrue(self.events.empty())
        self.assertEqual(self.engine._dictation_buffer.frames, [])

    def test_dictation_audio_bypasses_command_router(self):
        self.engine._dirty = False
        self.engine._dictation_buffer = Mock(feed=Mock(return_value=None))
        self.engine._on_utterance = Mock()
        self.engine.rec_paused = Mock()
        self.engine.rec_paused.AcceptWaveform.return_value = False
        self.engine._step(b"speech containing copy or delete")
        self.engine._on_utterance.assert_not_called()

    def test_explicit_stop_can_cancel_dictation(self):
        self.engine._dirty = False
        self.engine._dictation_buffer = Mock()
        self.engine.router.table["stop pilot"] = compile_command("stop pilot", {"builtin": "stop_all"})
        self.engine.rec_paused = Mock()
        self.engine.rec_paused.Result.return_value = '{"text":"stop pilot","result":[{"conf":0.95},{"conf":0.97}]}'
        self.engine._step(b"stop pilot")
        self.assertIsNone(self.engine._dictation_buffer)
        self.assertEqual(self.events.get_nowait()[1].command.builtin, "stop_all")

    def test_result_is_delivered_once_as_text(self):
        self.ready_result()
        self.engine._poll_dictation()
        self.assertEqual(self.events.qsize(), 1)
        kind, result = self.events.get_nowait()
        self.assertEqual(kind, "dictation")
        self.assertIn("Copy this paragraph", result[0])

    @patch("pilot_voice.type_text")
    @patch("pilot_voice.foreground_window", return_value=123)
    def test_result_types_literal_unicode_text_and_returns_to_commands(self, _, type_text):
        self.ready_result("Café — copy this.")
        self.system().pump(None, 0)
        type_text.assert_called_once_with("Café — copy this.")
        self.assertIsNone(self.engine._dictation_future)
        self.assertEqual(self.engine.status, "LISTENING")

    @patch("pilot_voice.type_text")
    @patch("pilot_voice.foreground_window", return_value=456)
    def test_focus_change_does_not_type_into_another_window(self, _, type_text):
        self.ready_result()
        self.system().pump(None, 0)
        type_text.assert_not_called()

    @patch("pilot_voice.type_text")
    def test_cancel_discards_already_queued_text(self, type_text):
        self.ready_result()
        self.engine.cancel_dictation()
        self.system().pump(None, 0)
        type_text.assert_not_called()

    def test_calibration_event_reset_cancels_pending_dictation(self):
        self.ready_result()
        self.system().clear_events()
        self.assertTrue(self.events.empty())
        self.assertIsNone(self.engine._dictation_future)

    @patch("pilot_voice.type_text")
    def test_dry_run_only_prints_transcript(self, type_text):
        self.ready_result()
        self.system(dry=True).pump(None, 0)
        type_text.assert_not_called()
        self.assertIn("DRY RUN dictation", self.output.getvalue())

    def test_cancel_during_capture_never_submits_audio(self):
        buffer = Mock()
        buffer.feed.side_effect = lambda data: (self.engine.cancel_dictation(), SPEECH)[1]
        self.engine._dictation_buffer = buffer
        self.engine._record_dictation(SPEECH)
        self.assertIsNone(self.engine._dictation_future)

    def test_whisper_failure_recovers_command_mode(self):
        self.engine._dictation_future = Future()
        self.engine._dictation_future.set_exception(RuntimeError("test inference failure"))
        self.engine._poll_dictation()
        self.assertIsNone(self.engine._dictation_future)
        self.assertIn("transcription failed", self.output.getvalue())

    def test_hand_mute_cancels_captured_audio(self):
        self.engine._dirty = False
        self.engine._dictation_buffer = Mock()
        self.engine.muted = True
        self.engine._step(SPEECH)
        self.assertIsNone(self.engine._dictation_buffer)
        self.assertEqual(self.engine.status, "MUTED (open palm)")

    def test_pause_cancels_captured_audio(self):
        self.engine._dirty = False
        self.engine._dictation_buffer = Mock()
        self.engine.paused = True
        self.engine.rec_paused = Mock()
        self.engine.rec_paused.AcceptWaveform.return_value = False
        self.engine.rec_paused.PartialResult.return_value = '{"partial": ""}'
        self.engine._step(SILENCE)
        self.assertIsNone(self.engine._dictation_buffer)
        self.assertEqual(self.engine.status, "PAUSED")

    def test_unk_wrapped_stop_phrase_does_not_cancel_dictation(self):
        self.engine._dirty = False
        self.engine._dictation_buffer = Mock(feed=Mock(return_value=None))
        self.engine.router.table["stop pilot"] = compile_command("stop pilot", {"builtin": "stop_all"})
        self.engine.rec_paused = Mock()
        self.engine.rec_paused.AcceptWaveform.return_value = True
        self.engine.rec_paused.Result.return_value = (
            '{"text":"[unk] stop pilot [unk]","result":[{"conf":0.99},{"conf":0.99}]}'
        )
        self.engine._step(b"dont stop pilot testing")
        self.assertIsNotNone(self.engine._dictation_buffer)
        self.assertTrue(self.events.empty())

    def test_multiword_stop_all_alias_cancels_dictation_but_single_word_stop_does_not(self):
        self.engine._dirty = False
        self.engine._dictation_buffer = Mock(feed=Mock(return_value=None))
        stop_cmd = compile_command("stop pilot", {"builtin": "stop_all"})
        self.engine.router.table["stop"] = stop_cmd
        self.engine.router.table["quit pilot"] = stop_cmd
        self.engine.rec_paused = Mock()
        self.engine.rec_paused.AcceptWaveform.return_value = True
        self.engine.rec_paused.Result.return_value = '{"text":"stop","result":[{"conf":0.99}]}'
        self.engine._step(b"stop")
        self.assertIsNotNone(self.engine._dictation_buffer)
        self.assertTrue(self.events.empty())

        self.engine.rec_paused.Result.return_value = (
            '{"text":"quit pilot","result":[{"conf":0.95},{"conf":0.96}]}'
        )
        self.engine._step(b"quit pilot")
        self.assertIsNone(self.engine._dictation_buffer)
        self.assertEqual(self.events.get_nowait()[1].command.builtin, "stop_all")

    def test_whisper_failure_resets_status_to_listening(self):
        self.engine.status = "TRANSCRIBING"
        self.engine._dictation_future = Future()
        self.engine._dictation_future.set_exception(RuntimeError("boom"))
        self.engine._poll_dictation()
        self.assertIsNone(self.engine._dictation_future)
        self.assertEqual(self.engine.status, "LISTENING")

    def test_dictate_while_whisper_loading_is_handled_gracefully(self):
        self.engine.whisper = None
        self.engine._whisper_loading = True
        self.engine.begin_dictation()
        self.assertIsNone(self.engine._dictation_buffer)
        self.assertIn("still loading", self.output.getvalue())

    def test_transcribing_mode_logs_transcribing_not_paused(self):
        self.engine.router.table["copy"] = compile_command("copy", {"keys": "ctrl+c"})
        self.engine._on_utterance({"text": "copy"}, b"audio", paused_rec=False, busy=True)
        out = self.output.getvalue()
        self.assertIn("transcribing dictation", out)
        self.assertNotIn("listener paused", out)
        self.assertTrue(self.events.empty())

    def test_poll_dictation_runs_on_idle_audio_queue(self):
        fake_q = Mock()
        calls = {"n": 0}

        def get_side_effect(timeout=0.2):
            calls["n"] += 1
            if calls["n"] == 1:
                raise queue.Empty()
            self.engine._halt.set()
            raise queue.Empty()

        fake_q.get.side_effect = get_side_effect
        self.engine._dictation_target = 123
        self.engine._dictation_future = Future()
        self.engine._dictation_future.set_result("idle queue transcript")

        fake_stream = Mock()
        fake_stream.device = 0
        fake_stream.__enter__ = Mock(return_value=fake_stream)
        fake_stream.__exit__ = Mock(return_value=False)

        fake_sd = SimpleNamespace(
            RawInputStream=Mock(return_value=fake_stream),
            query_devices=Mock(return_value={"name": "FakeMic"}),
        )
        fake_vosk = SimpleNamespace(
            KaldiRecognizer=Mock(return_value=Mock()),
            Model=Mock(return_value=Mock()),
            SetLogLevel=Mock(),
        )
        with patch.dict("sys.modules", {"sounddevice": fake_sd, "vosk": fake_vosk}), \
                patch("pilot_voice.ensure_vosk_model", return_value=Path("fake-vosk")), \
                patch("pilot_voice.queue.Queue", return_value=fake_q):
            self.engine.run()

        kind, payload = self.events.get_nowait()
        self.assertEqual(kind, "dictation")
        self.assertEqual(payload[0], "idle queue transcript")


class WhisperModelTests(unittest.TestCase):
    def test_default_model_is_base_en(self):
        self.assertEqual(DEFAULT_WHISPER_MODEL, "base.en")

    def test_ensure_whisper_model_returns_existing_local_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ensure_whisper_model(tmp), str(Path(tmp)))

    @unittest.skipUnless(importlib.util.find_spec("faster_whisper") is not None, "faster-whisper not installed")
    def test_ensure_whisper_model_uses_cache_then_downloads_to_app_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "app"
            legacy_dir = Path(tmp) / "legacy"
            (legacy_dir / "whisper").mkdir(parents=True)

            # 1) Cache hit in LEGACY_DIR avoids download
            with patch.object(pilot_dictation, "APP_DIR", app_dir), \
                    patch.object(pilot_dictation, "LEGACY_DIR", legacy_dir), \
                    patch("faster_whisper.utils.download_model", return_value="/cached/model") as dl:
                self.assertEqual(ensure_whisper_model("distil-medium.en"), "/cached/model")
                dl.assert_called_once_with(
                    "distil-medium.en", cache_dir=str(legacy_dir / "whisper"), local_files_only=True
                )

            # 2) Cache miss downloads into APP_DIR / "whisper" and logs before downloading
            def miss_then_hit(name, cache_dir, local_files_only):
                if local_files_only:
                    raise OSError("cache miss")
                return "/downloaded/model"

            buf = io.StringIO()
            with patch.object(pilot_dictation, "APP_DIR", app_dir), \
                    patch.object(pilot_dictation, "LEGACY_DIR", legacy_dir), \
                    patch("faster_whisper.utils.download_model", side_effect=miss_then_hit) as dl, \
                    redirect_stdout(buf):
                self.assertEqual(ensure_whisper_model("distil-medium.en"), "/downloaded/model")
            self.assertIn("downloading Whisper 'distil-medium.en'", buf.getvalue())
            self.assertEqual(dl.call_args_list[-1].kwargs["cache_dir"], str(app_dir / "whisper"))
            self.assertFalse(dl.call_args_list[-1].kwargs["local_files_only"])

            # 3) ValueError propagates directly; network errors become RuntimeError
            with patch.object(pilot_dictation, "APP_DIR", app_dir), \
                    patch.object(pilot_dictation, "LEGACY_DIR", legacy_dir), \
                    patch("faster_whisper.utils.download_model", side_effect=ValueError("bad model")):
                with self.assertRaises(ValueError):
                    ensure_whisper_model("nonexistent-model")

            with patch.object(pilot_dictation, "APP_DIR", app_dir), \
                    patch.object(pilot_dictation, "LEGACY_DIR", legacy_dir), \
                    patch("faster_whisper.utils.download_model", side_effect=OSError("offline")), \
                    redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError) as ctx:
                    ensure_whisper_model("distil-medium.en")
                self.assertIn("--whisper-model", str(ctx.exception))

    def test_transcribe_normalizes_quiet_audio_and_uses_tuned_options(self):
        whisper = object.__new__(LocalWhisper)
        whisper.model = Mock()
        whisper.model.transcribe.return_value = ([SimpleNamespace(text=" hello world ")], None)
        # Quiet signal (amplitude ~0.05) with DC offset
        pcm = (np.array([1000, 2600, 1000, -600], dtype="<i2")).tobytes()
        text = whisper.transcribe(pcm)
        self.assertEqual(text, "hello world")
        args, kwargs = whisper.model.transcribe.call_args
        audio = args[0]
        self.assertAlmostEqual(float(audio.mean()), 0.0, places=5)
        self.assertGreater(float(np.max(np.abs(audio))), 0.15)
        self.assertEqual(kwargs["beam_size"], 1)
        self.assertEqual(kwargs["best_of"], 1)
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertTrue(kwargs["without_timestamps"])
        self.assertEqual(kwargs["no_speech_threshold"], 0.6)
        self.assertFalse(kwargs["condition_on_previous_text"])
        self.assertFalse(kwargs["vad_filter"])

        # Very quiet mic hiss is rejected before calling Whisper (prevents phantom hallucinations)
        whisper.model.transcribe.reset_mock()
        hiss = (np.array([20, -25, 15, -18], dtype="<i2")).tobytes()
        self.assertEqual(whisper.transcribe(hiss), "")
        whisper.model.transcribe.assert_not_called()

        # High no_speech_prob segments are dropped
        whisper.model.transcribe.return_value = (
            [SimpleNamespace(text="you're", no_speech_prob=0.85, avg_logprob=-0.4)],
            None,
        )
        self.assertEqual(whisper.transcribe(pcm), "")

    def test_live_dictation_buffer_and_local_agreement_streaming(self):
        vad = SimpleNamespace(is_speech=lambda frame, _: frame == SPEECH)
        buf = LiveDictationBuffer(clause_gap=0.40, idle_exit=1.0, live_min_s=0.40, live_step_s=0.30, vad=vad)

        # Feed 1.0s of speech -> emits incremental ("live", ...) snapshots while speaking
        ev1 = buf.feed(SPEECH * 50)
        live_evs = [e for e in ev1 if e[0] == "live"]
        self.assertGreaterEqual(len(live_evs), 2)

        # Brief 0.40s pause -> flushes completed clause without exiting live dictation
        ev2 = buf.feed(SILENCE * 20)
        self.assertEqual([e[0] for e in ev2], ["flush"])
        self.assertEqual(ev2[0][1], 0)

        # Prolonged silence after speech -> emits ("done", ...) to return to commands
        ev3 = buf.feed(SILENCE * 60)
        self.assertEqual([e[0] for e in ev3], ["done"])

        # LocalAgreement-2 commits only agreed prefix, holds back frontier word, handles spacing & stop phrase
        tracker = LiveAgreementTracker()
        out1, stop1 = tracker.on_live(0, "Hello this is a life")
        self.assertEqual((out1, stop1), ("", False))
        out2, stop2 = tracker.on_live(0, "Hello, this is a live test")
        self.assertEqual((out2, stop2), ("Hello, this is a", False))
        # Trailing stop-dictation prefix is held back until confirmed
        out3, stop3 = tracker.on_live(0, "Hello, this is a live test stop")
        self.assertEqual((out3, stop3), (" live test", False))
        out4, stop4 = tracker.on_live(0, "Hello, this is a live test stop dictating.")
        self.assertEqual((out4, stop4), ("", True))
        self.assertEqual(strip_stop_phrase("See you later, stop dictating!"), ("See you later", True))

    @patch("pilot_voice.type_text")
    @patch("pilot_voice.foreground_window", return_value=777)
    def test_live_dictation_streams_chunks_and_stops_on_stop_phrase(self, _fg, mock_type):
        events = queue.Queue()
        engine = VoiceEngine(Router({}), events)
        engine._reset = Mock()
        transcripts = iter([
            "Hello world this",
            "Hello world this is live",
            "Hello world this is live stop dictating",
        ])
        engine.whisper = Mock(transcribe=Mock(side_effect=lambda *_a, **_kw: next(transcripts)))
        try:
            with patch("pilot_voice.window_title", return_value="Untitled - Notepad"):
                engine.begin_dictation()
            # Replace VAD with deterministic fake speech detector
            engine._dictation_buffer = LiveDictationBuffer(
                clause_gap=0.40, idle_exit=1.2, live_min_s=0.40, live_step_s=0.40,
                vad=SimpleNamespace(is_speech=lambda frame, _: frame == SPEECH),
            )
            system = object.__new__(VoiceSystem)
            system.engine, system.events, system.hand = engine, events, None
            system.act = Mock(dry=False)
            system._poll_config = Mock()

            # Step 1: initial live pass (buffers first pass)
            engine._record_dictation(SPEECH * 20)
            engine._dictation_pool.submit(lambda: None).result(timeout=2)
            system.pump(None, 0)
            # Step 2: second live pass agrees on "Hello world this" -> live-typed immediately!
            engine._record_dictation(SPEECH * 20)
            engine._dictation_pool.submit(lambda: None).result(timeout=2)
            system.pump(None, 0)
            # Step 3: pause flushes tail with "stop dictating" -> types " is live" and exits to LISTENING
            engine._record_dictation(SILENCE * 25)
            engine._dictation_pool.submit(lambda: None).result(timeout=2)
            system.pump(None, 0)

            typed = "".join(c.args[0] for c in mock_type.call_args_list)
            self.assertEqual(typed, "Hello world this is live")
            self.assertEqual(engine.status, "LISTENING")
        finally:
            engine.stop()

    @patch("pilot_voice.type_text")
    @patch("pilot_voice.foreground_window", return_value=777)
    def test_inline_one_breath_dictation_strips_trigger_and_types(self, _fg, mock_type):
        events = queue.Queue()
        table = {"dictate": compile_command("dictate", {"builtin": "dictate", "fuzzy": False})}
        engine = VoiceEngine(Router(table), events)
        engine._reset = Mock()
        engine._transcribe = Mock(return_value="dictate hello world")
        engine.whisper = Mock(transcribe=Mock(return_value="Dictate, hello world."))
        try:
            with patch("pilot_voice.window_title", return_value="Untitled - Notepad"):
                engine._on_utterance({"text": "dictate [unk]"}, b"pcm-bytes", False)
            engine._dictation_future.result(timeout=2)
            engine._poll_dictation()
            system = object.__new__(VoiceSystem)
            system.engine, system.events, system.hand = engine, events, None
            system.act = Mock(dry=False)
            system._poll_config = Mock()
            system.pump(None, 0)
            mock_type.assert_called_once_with("hello world.")

            # Also handle 'dictate [unk]' in command guess when free transcript dropped 'dictate'
            mock_type.reset_mock()
            engine._transcribe = Mock(return_value="how do i say hello")
            engine.whisper = Mock(transcribe=Mock(return_value="How do I say hello?"))
            with patch("pilot_voice.window_title", return_value="Untitled - Notepad"):
                engine._on_utterance(
                    {"text": "dictate [unk]", "result": [{"word": "dictate", "conf": 1.0}]},
                    b"pcm-bytes",
                    False,
                )
            engine._dictation_future.result(timeout=2)
            engine._poll_dictation()
            system.pump(None, 0)
            mock_type.assert_called_once_with("How do I say hello?")
        finally:
            engine.stop()

    @patch("pilot_voice.type_text")
    def test_dictation_from_pilot_preview_window_allows_typing_into_next_window(self, mock_type):
        events = queue.Queue()
        engine = VoiceEngine(Router({}), events)
        engine._reset = Mock()
        engine.whisper = Mock()
        try:
            with patch("pilot_voice.foreground_window", return_value=111), \
                    patch("pilot_voice.window_title", return_value="Pilot"):
                engine.begin_dictation()
            self.assertIsNone(engine._dictation_target)
            engine._dictation_future = Future()
            engine._dictation_future.set_result("typed into notepad")
            engine._poll_dictation()
            system = object.__new__(VoiceSystem)
            system.engine, system.events, system.hand = engine, events, None
            system.act = Mock(dry=False)
            system._poll_config = Mock()
            with patch("pilot_voice.foreground_window", return_value=222):
                system.pump(None, 0)
            mock_type.assert_called_once_with("typed into notepad")
        finally:
            engine.stop()

    def test_clean_dictation_text_strips_fillers_and_preserves_meaning(self):
        self.assertEqual(clean_dictation_text("Um, we need to fix this."), "We need to fix this.")
        self.assertEqual(clean_dictation_text("it seems to be oh"), "it seems to be")
        self.assertEqual(
            clean_dictation_text("it's saying, um, and, oh, we don't want that."),
            "it's saying, and, we don't want that.",
        )
        self.assertEqual(clean_dictation_text("uhh I I think the the app works"), "I think the app works")
        self.assertEqual(clean_dictation_text("Oh no, wait"), "Oh no, wait")
        self.assertEqual(clean_dictation_text("oh yeah that works"), "oh yeah that works")
        self.assertEqual(clean_dictation_text("erm hmm mhm"), "")
        self.assertEqual(clean_dictation_text("Hello, world!"), "Hello, world!")

    def test_live_agreement_tracker_cleans_fillers(self):
        tracker = LiveAgreementTracker()
        out, stopped = tracker.on_flush(0, "Um, hello uh world, oh, thanks.")
        self.assertFalse(stopped)
        self.assertEqual(out, "Hello world, thanks.")

    @patch("pilot_voice.foreground_window", return_value=123)
    def test_begin_dictation_with_initial_text_emits_and_stays_live(self, _):
        events = queue.Queue()
        engine = VoiceEngine(Router({}), events)
        engine._reset = Mock()
        engine.whisper = Mock()
        try:
            engine.begin_dictation(initial_text="Um, what are you doing")
            self.assertEqual(engine.status, "DICTATING")
            self.assertIsNotNone(engine._dictation_buffer)
            self.assertTrue(engine._dictation_buffer.had_any_speech)
            self.assertTrue(engine._live_tracker.typed_any)
            kind, payload = events.get_nowait()
            self.assertEqual(kind, "dictation_chunk")
            self.assertEqual(payload[0], "What are you doing")
            self.assertEqual(payload[1], 123)
        finally:
            engine.stop()


if __name__ == "__main__":
    unittest.main()
