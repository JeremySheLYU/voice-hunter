"""R10 vocal refinement checks without downloading a model."""
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import extraction, singing, singing_refined as refined


class Echo:
    """Keep vocals in phase and reverse 'other', with distinct channel order."""
    def run(self, names, feed):
        x = feed["mix"]
        return [np.stack((x * 0, x * 0, -x, x), axis=1)]


class RefinementTests(unittest.TestCase):
    def test_refinement_is_explicit_and_rejects_incompatible_targets(self):
        mix = np.ones((8, 2), np.float32)
        expected = (mix, mix * 0, {"passes": 2, "other_gain_max": .07})
        with patch.object(refined, "extract", return_value=expected) as run, \
                patch.object(singing, "extract", return_value=expected[:2]) as single:
            extraction.separate_clip(mix, extraction.SINGING_MODE)
            single.assert_called_once_with(mix)
            with self.assertRaisesRegex(ValueError, "vocals"):
                extraction.separate_clip(mix, extraction.REFINED_MODE, "speech")
            run.assert_not_called()
            _, _, info = extraction.separate_clip(mix, extraction.REFINED_MODE)
            run.assert_called_once_with(mix)
            self.assertEqual(info["target"], "vocals")
            self.assertEqual(info["route"], "htdemucs-refined")
            self.assertEqual(info["other_gain_max"], .07)

    def test_invalid_model_output_is_rejected(self):
        mix = np.ones((3, 2), np.float32)
        with patch.object(singing, "_resample", return_value=mix), \
                patch.object(Echo, "run", return_value=[mix]):
            with self.assertRaises(ValueError):
                refined._second_view(mix, Echo())

    def test_input_validation_and_no_model_calls_on_silence(self):
        with patch.object(singing, "available", return_value=True), \
                patch.object(singing, "_session", side_effect=AssertionError("unexpected inference")):
            for invalid in (np.zeros((0, 2)), np.zeros((10, 1)), np.array([[np.nan, 0]])):
                with self.assertRaises(ValueError):
                    refined.extract(invalid)
            mix = np.zeros((25, 2), np.float32)
            voice, residual, meta = refined.extract(mix)
            np.testing.assert_array_equal(voice + residual, mix)
            self.assertEqual(meta, {"passes": 0, "other_gain_max": 0.})

    def test_recovery_requires_partial_agreement_and_caps_other(self):
        mix = np.array([[1., -1.], [-1., 1.]], dtype=np.float32)
        weak = mix * .05
        noisy = weak + .03
        self.assertEqual(refined._gain(mix, weak, weak, mix), 0)
        self.assertEqual(refined._gain(mix, weak, -noisy, mix), 0)
        self.assertEqual(refined._gain(mix, mix, mix + .5, mix), 0)
        self.assertEqual(refined._gain(mix, weak * .01, noisy * .01, mix), 0)
        self.assertEqual(refined._gain(mix, weak, noisy, mix * .01), .2)
        gain = refined._gain(mix, weak, noisy, mix)
        self.assertGreater(gain, 0)
        self.assertLessEqual(gain, 1.5 * np.sqrt(np.mean(((weak + noisy) * .5) ** 2)) + 1e-7)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_resampling_shift_inversion_channel_order_and_overlap(self):
        for length in (1, 931, singing.SEGMENT * 2 + 323):
            with self.subTest(length=length):
                mix = np.zeros((length, 2), dtype=np.float32)
                mix[length // 2] = [.4, -.4]
                first, other = refined._second_view(mix, Echo())
                self.assertEqual(first.shape, mix.shape)
                self.assertEqual(np.argmax(abs(first[:, 0])), length // 2)
                self.assertGreater(first[length // 2, 0], .25)
                np.testing.assert_allclose(first[:, 0], -first[:, 1], atol=1e-7)
                np.testing.assert_allclose(first, -other, atol=1e-7)

    def test_additive_residual_and_smooth_transition(self):
        mix = np.tile(np.array([[1., -1.]], np.float32), (2 * refined.BLOCK, 1))
        first = mix * .05
        second = first.copy()
        second[:refined.BLOCK] += .03
        with patch.object(singing, "extract", return_value=(first, mix - first)), \
                patch.object(singing, "_weight_key", return_value=(None, 0, 0, 0)), \
                patch.object(singing, "_session", return_value=Echo()), \
                patch.object(refined, "_second_view", return_value=(second, mix)):
            voice, residual, meta = refined.extract(mix)
        self.assertGreater(meta["other_gain_max"], 0)
        self.assertEqual(meta["passes"], 2)
        np.testing.assert_allclose(voice + residual, mix, atol=1e-7)
        gains = (voice - .5 * (first + second))[:, 0]
        self.assertLess(np.max(abs(np.diff(gains))), 1e-4)
        self.assertEqual(gains[-1], 0)


if __name__ == "__main__":
    unittest.main()
