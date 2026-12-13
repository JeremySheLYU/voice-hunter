"""Check singing mode discovery and dispatch without installing model weights."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import __main__ as cli, extraction


class SingingModeTests(unittest.TestCase):
    def test_optional_mode_is_independent_of_speech_models(self):
        with patch("voicehunter.processing.modes", side_effect=list):
            for installed in (True, False):
                with self.subTest(installed=installed), patch("voicehunter.singing.available", return_value=installed):
                    choices = {entry["id"]: entry for entry in extraction.modes()}
                    self.assertEqual(extraction.SINGING_MODE in choices, installed)
                    if installed:
                        self.assertEqual(choices[extraction.SINGING_MODE]["options"][0]["value"], "vocals")

    def test_cli_default_sends_original_audio_directly_to_singing_model(self):
        audio = np.random.default_rng(27).normal(0, .05, (480, 2)).astype("f4")
        vocals = audio * .75
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "stems"
            args = ["voicehunter", "process", "song.wav", "--out", str(out), "--mode", extraction.SINGING_MODE]
            with patch.object(sys, "argv", args), patch.object(cli, "load_media", return_value=(audio, {})), \
                    patch("voicehunter.singing.extract", return_value=(vocals, audio - vocals)) as model, \
                    patch("voicehunter.processing.separate_clip") as speech, redirect_stdout(StringIO()):
                cli.main()
            self.assertIs(model.call_args.args[0], audio)
            speech.assert_not_called()
            settings = json.loads((out / "settings.json").read_text())
            self.assertEqual(settings["target"], "vocals")
            self.assertEqual(settings["method"], extraction.SINGING_MODE)
            self.assertEqual(settings["route"], "htdemucs-v4")
            self.assertTrue((out / "target.wav").is_file())
            self.assertTrue((out / "remaining.wav").is_file())

    def test_conflicting_target_cannot_trigger_singing_model(self):
        with patch("voicehunter.singing.extract") as extract:
            with self.assertRaisesRegex(ValueError, "vocals"):
                extraction.separate_clip(None, extraction.SINGING_MODE, "speech")
            extract.assert_not_called()


if __name__ == "__main__":
    unittest.main()
