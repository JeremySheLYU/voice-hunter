"""Exercise the real chunking and resampling with deterministic stand-in stems."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import singing


class IdentitySession:
    def run(self, names, feed):
        # All four output stems echo the model input, allowing sample-by-sample checks.
        return [np.broadcast_to(feed["mix"][:, None], (1, 4, 2, singing.SEGMENT))]


class SingingTests(unittest.TestCase):
    def test_overlap_normalization_and_stereo_alignment(self):
        length = 2 * singing.SEGMENT + 91
        starts = singing.window_starts(length)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1] + singing.SEGMENT, length)
        self.assertTrue(all(0 < b - a <= singing.HOP for a, b in zip(starts, starts[1:])))
        audio = np.random.default_rng(32).normal(0, .04, (length, 2)).astype("f4")
        np.testing.assert_allclose(singing._predict(audio, IdentitySession()), audio, atol=1e-7)

    def test_disagreement_fades_across_the_overlap(self):
        length = singing.SEGMENT + singing.HOP
        audio = np.tile(np.array([[-1., -1.], [1., 1.]], "f4"), (length // 2 + 1, 1))[:length]
        first = np.zeros((singing.SEGMENT, 2), dtype="f4")
        with patch.object(singing, "_window_vocals", side_effect=[first, first + 1]):
            result = singing._predict(audio, None)[:, 0]
        self.assertAlmostEqual(float(result[-1] - result[0]), 1., places=4)
        delta = np.diff(result)
        self.assertGreaterEqual(float(delta.min()), -1e-7)
        self.assertLess(float(delta.max()), 2. / (singing.SEGMENT - singing.HOP))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_return_to_original_sample_grid(self):
        for length in (1, 1933):
            with self.subTest(length=length):
                audio = np.zeros((length, 2), dtype="f4")
                center = length // 2
                audio[center] = [.4, -.4]
                with patch.object(singing, "available", return_value=True), \
                        patch.object(singing, "_weight_key", return_value=(None, 0, 0, 0)), \
                        patch.object(singing, "_session", return_value=IdentitySession()):
                    target, residual = singing.extract(audio)
                self.assertEqual(audio.shape, target.shape)
                self.assertEqual(np.argmax(abs(target[:, 0])), center)
                self.assertGreater(target[center, 0], .25)
                np.testing.assert_allclose(target[:, 0], -target[:, 1], atol=1e-7)
                np.testing.assert_allclose(target + residual, audio, atol=1e-7)

    def test_invalid_replacement_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "model.onnx"
            source = Path(directory) / "bad.onnx"
            destination.write_bytes(b"previous")
            source.write_bytes(b"invalid")
            with patch.object(singing, "WEIGHTS", destination):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    singing.install(source)
            self.assertEqual(destination.read_bytes(), b"previous")
            self.assertEqual(set(Path(directory).iterdir()), {source, destination})


if __name__ == "__main__":
    unittest.main()
