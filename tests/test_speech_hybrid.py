"""Regressions for speech recovery, near-silent vocals and spatial routing."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import extraction, speech_hybrid as hybrid
from voicehunter.adaptive_speech import NO_SPEECH


class HybridSpeechTests(unittest.TestCase):
    def setUp(self):
        self.x = np.full((48000, 2), .1, dtype=np.float32)
        self.x[::2] *= -1
        self.gate = {"threshold": .2, "coefficients": np.array([1., 0.]), "bias": 0.}
        self.router = {"threshold": -.04, "coefficients": np.array([0., 1.]), "bias": 0.}
        for override in (
            patch.object(hybrid.music_enhancer, "available", return_value=True),
            patch.object(hybrid.singing, "available", return_value=True),
            patch.object(hybrid.music_speech, "load_gate", return_value=self.gate),
            patch.object(hybrid.music_router, "load_router", return_value=self.router),
        ):
            override.start()
            self.addCleanup(override.stop)

    def separate(self, mode, raw, music):
        with patch.object(hybrid.adaptive_speech, "features", return_value=np.array([raw, music])):
            return extraction.separate_clip(self.x, mode, "speech")

    def test_recovery_requires_both_scores(self):
        with patch.object(hybrid.music_enhancer, "extract", return_value=(.4*self.x, .6*self.x)) as df, \
                patch.object(hybrid.music_speech, "decision") as decision:
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                self.separate(hybrid.ENVIRONMENT_MODE, -.1, -.8)
            df.assert_not_called()
            for raw, refined in ((.1, .4), (-.8, .8)):
                decision.return_value = (True, refined)
                with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, NO_SPEECH):
                    self.separate(hybrid.HYBRID_MODE, raw, -.8)
            decision.return_value = (True, .9)
            t, b, meta = self.separate(hybrid.HYBRID_MODE, -.1, -.8)
            self.assertTrue(meta["recovered"])
            np.testing.assert_allclose(t+b, self.x)

    def test_instrument_or_faint_vocal_estimate_is_rejected(self):
        with patch.object(hybrid.singing, "extract") as demucs, \
                patch.object(hybrid.music_speech, "decision") as decision:
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                self.separate(hybrid.HYBRID_MODE, -.8, .9)
            demucs.assert_not_called()
            demucs.return_value = .001*self.x, .999*self.x
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                self.separate(hybrid.HYBRID_MODE, .6, .9)
            decision.assert_not_called()
            demucs.return_value = .4*self.x, .6*self.x
            decision.return_value = (False, -.3)
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                self.separate(hybrid.HYBRID_MODE, .6, .9)
            decision.return_value = (True, .9)
            t, b, meta = self.separate(hybrid.HYBRID_MODE, .1, .9)
            self.assertEqual(meta["route"], "music-htdemucs")
            self.assertTrue(meta["recovered"])
            np.testing.assert_allclose(t+b, self.x)

    def test_preserve_estimates_for_ambiguous_music_and_spatial_input(self):
        with patch.object(hybrid.processing, "separate_clip",
                          return_value=(self.x, self.x*0, {"route": "original"})) as old:
            self.separate(hybrid.HYBRID_MODE, .8, .1)
            self.separate(hybrid.ENVIRONMENT_MODE, .8, .9)
            with patch.object(hybrid.adaptive_speech, "low_spatial_rank", return_value=False):
                self.separate(hybrid.HYBRID_MODE, .8, .9)
            self.assertEqual(old.call_count, 3)
            for call in old.call_args_list:
                self.assertEqual(call.args[1:], ("speech-music-aware", "speech"))


if __name__ == "__main__":
    unittest.main()
