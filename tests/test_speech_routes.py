"""Regression checks for the experimental mode's presence gate and stereo routing."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import workbench
from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS


class SpeechRoutingTests(unittest.TestCase):
    def setUp(self):
        signal = np.random.default_rng(70).normal(0, .02, (48000, 2)).astype("f4")
        self.stereo = signal
        self.mono = np.repeat(signal[:, :1], 2, axis=1)

    def test_rejected_input_never_enters_a_separator(self):
        with patch("voicehunter.music_speech.decision", return_value=(False, -.5)), \
                patch("voicehunter.engine.separate_clip") as separator, \
                patch("voicehunter.speech_mask.refine") as mask:
            for audio in (self.stereo, self.mono):
                with self.assertRaisesRegex(ValueError, NO_SPEECH):
                    workbench.separate_clip(audio, workbench.MODE, "speech")
            separator.assert_not_called()
            mask.assert_not_called()

    def test_spatial_refusal_uses_rnnoise_once(self):
        estimates = self.stereo.copy(), self.stereo * 0, {}
        with patch("voicehunter.music_speech.decision", return_value=(True, .8)), \
                patch("voicehunter.speech_rooms.use_enhancer", return_value=False), \
                patch("voicehunter.engine.separate_clip", side_effect=[
                    ValueError(next(iter(SPATIAL_REFUSALS))), estimates]) as separator:
            target, rest, meta = workbench.separate_clip(self.stereo, workbench.MODE, "speech")
            self.assertEqual([call.args[1] for call in separator.call_args_list], ["five-events", "rnnoise"])
            self.assertEqual(meta["route"], "spatial-refusal-rnnoise")
            np.testing.assert_array_equal(target + rest, self.stereo)

    def test_spatial_execution_errors_propagate(self):
        with patch("voicehunter.music_speech.decision", return_value=(True, .8)), \
                patch("voicehunter.speech_rooms.use_enhancer", return_value=False), \
                patch("voicehunter.engine.separate_clip", side_effect=ValueError("broken backend")):
            with self.assertRaisesRegex(ValueError, "broken backend"):
                workbench.separate_clip(self.stereo, workbench.MODE, "speech")


if __name__ == "__main__":
    unittest.main()
