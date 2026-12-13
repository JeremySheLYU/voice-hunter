"""Coverage for the opt-in R9 path, without ONNX downloads."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import extraction, speech_hybrid as h
from voicehunter.adaptive_speech import NO_SPEECH


class VerifiedTests(unittest.TestCase):
    def setUp(self):
        self.x = np.full((48000, 2), .1, dtype=np.float32)
        self.x[::2] *= -1
        self.gate = dict(threshold=.2, coefficients=np.array([1., 0.]), bias=0.)
        router = dict(threshold=-.04, coefficients=np.array([0., 1.]), bias=0.)
        self.mock(h.music_speech, "load_gate", self.gate)
        self.mock(h.music_router, "load_router", router)
        self.mock(h.music_enhancer, "available", True)
        self.installed = self.mock(h.singing, "available", True)
        self.df = self.mock(h.music_enhancer, "extract", (.3*self.x, .7*self.x))
        self.ht = self.mock(h.singing, "extract", (.4*self.x, .6*self.x))
        self.raw = self.mock(h.adaptive_speech, "features", np.array([-.6, .15]))
        self.second = self.mock(h.adaptive_speech, "features_and_prior", (np.array([.8, -.2]), .7))

    def mock(self, obj, name, ret):
        p = patch.object(obj, name, return_value=ret)
        self.addCleanup(p.stop)
        return p.start()

    def run_mode(self, mode=h.VERIFIED_MODE):
        return extraction.separate_clip(self.x, mode, "speech")

    def test_weak_voice_moderate_music(self):
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.run_mode(h.HYBRID_MODE)
        self.ht.assert_not_called()
        for music in (.15, .8):
            self.raw.return_value = np.array([-.6, music])
            t, b, meta = self.run_mode()
            self.assertTrue(meta["recovered"])
            self.assertEqual(meta["route"], "music-htdemucs")
            self.assertEqual(meta["method"], "speech-verified")
            np.testing.assert_allclose(t+b, self.x)
            self.assertIs(self.second.call_args.args[0], t)
        self.df.assert_not_called()

    def test_sustained_instruments_need_class_evidence(self):
        for raw, music in ((.18, -.3), (.25, -.4), (.1, .25)):
            self.raw.return_value = np.array([raw, music])
            for refined, prior in ((.85, .1), (.45, .99)):
                self.second.return_value = (np.array([refined, 0]), prior)
                with self.subTest(raw=raw, refined=refined), self.assertRaisesRegex(ValueError, NO_SPEECH):
                    self.run_mode()

    def test_negligible_output_never_reencoded(self):
        self.ht.return_value = (.001*self.x, .999*self.x)
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.run_mode()
        self.second.assert_not_called()

    def test_noise_keeps_joint_threshold_and_fast_path(self):
        self.raw.return_value = np.array([-.8, -1.])
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.run_mode()
        self.raw.return_value = np.array([.1, -1.])
        self.assertTrue(self.run_mode()[2]["recovered"])
        self.second.reset_mock()
        self.raw.return_value = np.array([.8, -1.])
        self.assertFalse(self.run_mode()[2]["recovered"])
        self.second.assert_not_called()
        self.ht.assert_not_called()

    def test_spatial_path_and_unsupported_targets(self):
        with patch.object(h.adaptive_speech, "low_spatial_rank", return_value=False), \
                patch.object(h.processing, "separate_clip", return_value=(self.x, 0*self.x, {"route":"spatial"})):
            self.assertEqual(self.run_mode()[2]["route"], "spatial")
        with self.assertRaisesRegex(ValueError, "說話"):
            extraction.separate_clip(self.x, h.VERIFIED_MODE, "vocals")
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            extraction.separate_clip(self.x[:1000], h.VERIFIED_MODE, "speech")
        self.ht.assert_not_called()
        self.df.assert_not_called()

    def test_borderline_rhythmic_noise_gets_a_checked_fallback(self):
        self.raw.return_value = np.array([.3, .08])
        self.second.side_effect = [(np.array([.4, -.4]), .4), (np.array([.9, -.8]), .95)]
        t, b, meta = self.run_mode()
        self.assertEqual(meta["fallback_from"], "music-htdemucs")
        self.assertEqual(meta["route"], "environment-deepfilter")
        self.assertEqual(self.second.call_count, 2)
        np.testing.assert_allclose(t+b, self.x)
        self.ht.side_effect = ValueError("backend failed")
        with self.assertRaisesRegex(ValueError, "backend failed"):
            self.run_mode()
        self.df.assert_called_once()

    def test_strong_music_does_not_retry_a_failed_vocal(self):
        self.raw.return_value = np.array([.3, .9])
        self.second.return_value = (np.array([.3, -.4]), .2)
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.run_mode()
        self.df.assert_not_called()

    def test_visibility_follows_both_models(self):
        with patch.object(h.processing, "modes", side_effect=lambda: [{"id": h.processing.MUSIC_MODE}]):
            self.assertIn(h.VERIFIED_MODE, [m["id"] for m in extraction.modes()])
            self.installed.return_value = False
            self.assertNotIn(h.VERIFIED_MODE, [m["id"] for m in extraction.modes()])
            with self.assertRaisesRegex(ValueError, "HTDemucs"):
                self.run_mode()


if __name__ == "__main__":
    unittest.main()
