"""Check that music enhancement keeps existing speech and spatial decisions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import processing
from voicehunter.adaptive_speech import NO_SPEECH


class MusicRoutingTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.random.default_rng(19).normal(0, .03, (100, 2)).astype("f4")
        # Unit routing tests use a verified local stand-in for the installation check.
        for override in (patch("voicehunter.music_enhancer.available", return_value=True),
                         patch.object(processing, "SELECTION", Path(__file__))):
            override.start()
            self.addCleanup(override.stop)

    def test_absence_decision_precedes_music_enhancement(self):
        with patch("voicehunter.workbench.separate_clip", side_effect=ValueError(NO_SPEECH)), \
                patch("voicehunter.music_router.use_music_separator") as router:
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                processing.separate_clip(self.audio, processing.MUSIC_MODE, "speech")
            router.assert_not_called()

    def test_spatial_and_nonmusic_estimates_pass_through_unchanged(self):
        for route in ("spatial", "room-rnnoise"):
            stem = self.audio * .3
            response = stem, self.audio - stem, {"route": route}
            with patch("voicehunter.workbench.separate_clip", return_value=response), \
                    patch("voicehunter.music_router.use_music_separator", return_value=False), \
                    patch("voicehunter.music_enhancer.extract") as enhancer:
                foreground, background, meta = processing.separate_clip(self.audio, processing.MUSIC_MODE, "speech")
                self.assertIs(foreground, response[0])
                self.assertIs(background, response[1])
                self.assertEqual(meta["base_route"], route)
                enhancer.assert_not_called()

    def test_music_estimate_remains_additive(self):
        old, new = self.audio * .2, self.audio * .6
        with patch("voicehunter.workbench.separate_clip", return_value=(old, self.audio-old, {"route": "low-rank-refined"})), \
                patch("voicehunter.music_router.use_music_separator", return_value=True), \
                patch("voicehunter.music_enhancer.extract", return_value=(new, self.audio-new)), \
                patch("voicehunter.processing.blend_weight", return_value=.75):
            foreground, background, meta = processing.separate_clip(self.audio, processing.MUSIC_MODE, "speech")
            np.testing.assert_allclose(foreground, .25 * old + .75 * new, atol=1e-8)
            np.testing.assert_allclose(foreground + background, self.audio, atol=1e-8)
            self.assertEqual(meta["base_route"], "low-rank-refined")


if __name__ == "__main__":
    unittest.main()
