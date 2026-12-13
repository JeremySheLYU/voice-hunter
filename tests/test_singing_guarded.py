"""R11 consistency checks without ONNX inference or downloaded recordings."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import singing_guarded as guarded
from voicehunter import singing_refined as prior
from voicehunter import singing


class GuardedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(88)
        self.audio = rng.normal(0, .1, (prior.BLOCK, 2)).astype('f4')
        self.first = self.audio * .05
        self.second = self.first + rng.normal(0, .003, self.audio.shape).astype('f4')

    def test_persistent_voice_preserves_refinement(self):
        out, rest, meta = guarded._combine(self.audio, self.first, self.second, self.audio)
        original = prior._gain(self.audio, self.first, self.second, self.audio)
        self.assertGreater(original, 0)
        self.assertEqual(original, meta['other_gain_max'])
        self.assertEqual(meta['guarded_frames'], 0)
        np.testing.assert_allclose(out, (self.first + self.second)*.5 + self.audio*original)
        np.testing.assert_allclose(out + rest, self.audio, atol=1e-7)

    def test_isolated_chord_cannot_enable_other(self):
        for estimate in (self.first, self.second):
            estimate[guarded.FRAME * 3:] = 0
        self.assertGreater(prior._gain(self.audio, self.first, self.second, self.audio), 0)
        out, rest, meta = guarded._combine(self.audio, self.first, self.second, self.audio)
        self.assertEqual(meta['other_gain_max'], 0.)
        self.assertGreater(meta['guarded_frames'], 0)
        np.testing.assert_array_equal(out[guarded.FRAME * 3:], 0.)
        np.testing.assert_allclose(out + rest, self.audio, atol=1e-7)

    def test_weak_one_sided_bleed_is_attenuated(self):
        candidate = self.audio * .001
        out, rest, meta = guarded._combine(self.audio, candidate, candidate * 0, self.audio)
        self.assertEqual(meta['guarded_frames'], meta['frames'])
        self.assertLess(np.mean(out**2), .01 * np.mean(candidate**2))
        np.testing.assert_allclose(out + rest, self.audio, atol=1e-7)

    def test_partial_frames_overlap_and_stereo(self):
        # Three lengths include a singleton, two partial windows and overlapping blocks.
        for length in (1, guarded.FRAME + 3, 2*prior.BLOCK + 1):
            x = np.tile(np.array([[.1, -.1]], dtype='f4'), (length, 1))
            a = x * .05
            b = x * .03
            a[prior.BLOCK:] *= .01
            b[prior.BLOCK:] = 0
            y, rest, meta = guarded._combine(x, a, b, x)
            self.assertEqual(meta['frames'], (length + guarded.FRAME - 1) // guarded.FRAME)
            self.assertEqual(x.shape, y.shape)
            self.assertTrue(np.isfinite(y).all())
            np.testing.assert_allclose(y[:, 0], -y[:, 1], atol=1e-7)
            np.testing.assert_allclose(y + rest, x, atol=1e-7)

    def test_extract_and_silence(self):
        with patch.object(singing, 'extract', return_value=(self.first, self.audio-self.first)), \
                patch.object(singing, '_weight_key', return_value=(None, 0, 0, 0)), \
                patch.object(singing, '_session', return_value=object()), \
                patch.object(prior, '_second_view', return_value=(self.second, self.audio)) as run:
            out, rem, meta = guarded.extract(self.audio)
            run.assert_called_once()
            self.assertEqual(meta['passes'], 2)
            np.testing.assert_allclose(out + rem, self.audio, atol=1e-7)
        with patch.object(singing, 'available', return_value=True), \
                patch.object(prior, '_second_view', side_effect=AssertionError('unexpected inference')):
            x = self.audio[:13]*0
            out, rem, meta = guarded.extract(x)
            self.assertEqual(meta['passes'], 0)
            np.testing.assert_array_equal(out + rem, x)

    def test_rejects_malformed_input(self):
        for x in (np.zeros((0, 2)), np.zeros((32, 1)), np.array([[np.nan, 0]])):
            with self.assertRaises(ValueError):
                guarded.extract(x)


if __name__ == '__main__':
    unittest.main()
