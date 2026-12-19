import io
import json
import queue
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from pilot_apps import AppCatalog, AppEntry, parse_startapps_json
from pilot_voice import Actuator, Router, VoiceEngine, compile_command, load_commands


class AppCatalogTests(unittest.TestCase):
    def test_start_menu_scan_filters_junk_and_resolves_aliases(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Google Chrome.lnk").write_text("", encoding="utf-8")
            (root / "Visual Studio Code.lnk").write_text("", encoding="utf-8")
            (root / "Uninstall Google Chrome.lnk").write_text("", encoding="utf-8")
            (root / "App Manual.lnk").write_text("", encoding="utf-8")
            (root / "Bambu Studio.lnk").write_text("", encoding="utf-8")

            cat = AppCatalog(start_menu_dirs=[root], include_builtins=True)

            chrome = cat.resolve("chrome")
            self.assertIsNotNone(chrome)
            self.assertEqual(chrome.name, "Google Chrome")

            vscode = cat.resolve("vs code")
            self.assertIsNotNone(vscode)
            self.assertEqual(vscode.name, "Visual Studio Code")

            calc = cat.resolve("calc")
            self.assertIsNotNone(calc)
            self.assertEqual(calc.target, "calc.exe")

            bambu = cat.resolve("bambu studio")
            self.assertIsNotNone(bambu)
            self.assertEqual(bambu.name, "Bambu Studio")

            # Generic/junk/stopword/unsafe queries must not match
            self.assertIsNone(cat.resolve("uninstall"))
            self.assertIsNone(cat.resolve("manual"))
            self.assertIsNone(cat.resolve("this"))
            self.assertIsNone(cat.resolve("studio"))
            self.assertIsNone(cat.resolve("shutdown"))

    def test_parse_startapps_json_handles_single_and_list_and_filters_junk(self):
        single = json.dumps({"Name": "Spotify", "AppID": "SpotifyAB.SpotifyMusic_z!Spotify"})
        self.assertEqual(parse_startapps_json(single), [("Spotify", "SpotifyAB.SpotifyMusic_z!Spotify")])

        many = json.dumps([
            {"Name": "Spotify", "AppID": "SpotifyAB.SpotifyMusic_z!Spotify"},
            {"Name": "7-Zip Help", "AppID": "7z.help"},
            {"Name": "Check For Updates", "AppID": "updater"},
            {"Name": "WhatsApp", "AppID": "5319275A.WhatsAppDesktop!App"},
        ])
        pairs = parse_startapps_json(many)
        self.assertEqual([name for name, _ in pairs], ["Spotify", "WhatsApp"])

        cat = AppCatalog(scan_start_menu=False, include_builtins=False)
        self.assertEqual(cat.add_startapps(pairs), 2)
        entry = cat.resolve("whatsapp")
        self.assertIsNotNone(entry)
        self.assertEqual(entry.target, r"shell:AppsFolder\5319275A.WhatsAppDesktop!App")

    def test_grammar_phrases_includes_installed_aliases_and_builtins(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Google Chrome.lnk").write_text("", encoding="utf-8")
            cat = AppCatalog(start_menu_dirs=[root], include_builtins=True)
            phrases = cat.grammar_phrases()
            self.assertIn("open calculator", phrases)
            self.assertIn("open notepad", phrases)
            self.assertIn("open chrome", phrases)


class AppVoiceRoutingTests(unittest.TestCase):
    def test_commands_json_routes_preserves_builtins_and_routes_open_app(self):
        table, _, errors = load_commands(Path(__file__).resolve().parents[1] / "commands.json")
        self.assertEqual(errors, [])
        cat = AppCatalog(scan_start_menu=False, include_builtins=True)
        cat.add_startapps([("Google Chrome", "ChromeAppID"), ("Spotify", "SpotifyAppID")])
        router = Router(table, app_catalog=cat)

        # Existing commands.json entries must win over app launching
        self.assertEqual(router.route("open file").how, "exact")
        self.assertEqual(router.route("open settings").how, "exact")
        self.assertEqual(router.route("start menu").how, "exact")
        self.assertEqual(router.route("triple click").command.action["mouse"], "triple")

        # App launch commands route cleanly via "open"/"launch"/"start"
        for phrase, expected_name in (
            ("open chrome", "Google Chrome"),
            ("launch spotify", "Spotify"),
            ("start calculator", "Calculator"),
        ):
            with self.subTest(phrase=phrase):
                res = router.route(phrase)
                self.assertIsNotNone(res)
                self.assertEqual(res.how, "app")
                self.assertEqual(res.command.action["app"].name, expected_name)

    def test_voice_engine_fast_path_and_grammar_include_apps(self):
        cat = AppCatalog(scan_start_menu=False, include_builtins=True)
        cat.add_startapps([("Spotify", "SpotifyAppID")])
        events = queue.Queue()
        engine = VoiceEngine(Router({}, app_catalog=cat), events)
        self.addCleanup(engine.stop)
        engine._transcribe = Mock(return_value="")

        grammar = json.loads(engine._grammar())
        self.assertIn("open spotify", grammar)
        self.assertIn("open notepad", grammar)

        output = io.StringIO()
        with redirect_stdout(output):
            engine._on_utterance({"text": "open spotify"}, b"audio", False)
        engine._transcribe.assert_not_called()
        _, res = events.get_nowait()
        self.assertEqual(res.how, "app")
        self.assertEqual(res.command.action["app"].name, "Spotify")

    @patch("pilot_voice.launch_app")
    def test_actuator_launches_app_and_handles_triple_click_and_dry_run(self, mock_launch):
        pg = Mock()
        entry = AppEntry(name="Notepad", target="notepad.exe", kind="startfile")
        cat = AppCatalog(scan_start_menu=False, include_builtins=True)
        act = Actuator(pg, dry=False, app_catalog=cat)

        act.do(compile_command("open notepad", {"app": entry}))
        mock_launch.assert_called_once_with(entry)

        act.do(compile_command("triple click", {"mouse": "triple"}))
        pg.tripleClick.assert_called_once_with()

        dry_act = Actuator(pg, dry=True, app_catalog=cat)
        out = io.StringIO()
        with redirect_stdout(out):
            dry_act.do(compile_command("open notepad", {"app": entry}))
        self.assertIn("DRY RUN voice", out.getvalue())


if __name__ == "__main__":
    unittest.main()
