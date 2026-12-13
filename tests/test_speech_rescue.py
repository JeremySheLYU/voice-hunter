"""R10 dispatch, acoustic safeguards and recovery with synthetic model outputs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import extraction, singing_refined, speech_hybrid as h
from voicehunter.adaptive_speech import NO_SPEECH


class RescueTests(unittest.TestCase):
    def setUp(self):
        wave = np.random.default_rng(3).normal(0, .1, 48000).astype('f4')
        self.x = np.column_stack((wave, wave))
        self.y = self.x * .06
        self.stub(h.music_speech, 'load_gate', dict(threshold=.2, coefficients=np.array([1., 0.]), bias=0.))
        self.stub(h.music_router, 'load_router', dict(threshold=0., coefficients=np.array([0., 1.]), bias=0.))
        self.stub(h.music_enhancer, 'available', True)
        self.available = self.stub(h.singing, 'available', True)
        self.raw = self.stub(h.adaptive_speech, 'features', np.array([-.7, -.8]))
        self.features = self.stub(h.adaptive_speech, 'features_and_prior', (np.array([.6, 0.]), .55))
        self.df = self.stub(h.music_enhancer, 'extract', None)
        self.df.side_effect = lambda a: (a * .06, a * .94)
        self.ht = self.stub(h.singing, 'extract', (self.x, self.x * 0))

    def stub(self, obj, name, value):
        patcher = patch.object(obj, name, return_value=value)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def run_mode(self, mode=h.RESCUE_MODE):
        return extraction.separate_clip(self.x, mode, 'speech')

    def test_time_alignment_and_additive_residual(self):
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.run_mode(h.VERIFIED_MODE)
        self.df.reset_mock()
        target, residual, meta = self.run_mode()
        self.assertEqual(self.df.call_count, 2)
        np.testing.assert_array_equal(self.df.call_args.args[0], self.x[::-1])
        np.testing.assert_allclose(self.y, target)
        np.testing.assert_allclose(self.x, target+residual, atol=1e-7)
        self.assertEqual(meta['method'], h.RESCUE_MODE)
        self.assertEqual(meta['route'], 'environment-bidirectional')
        self.assertAlmostEqual(meta['time_agreement'], 1.)
        self.ht.assert_not_called()

    def test_one_sided_artifacts_are_rejected(self):
        for second in (self.y, -self.y[::-1], 0*self.y):
            self.df.side_effect = [(self.y, self.x-self.y), (second, self.x[::-1]-second)]
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                self.run_mode()

    def test_sustained_machinery_cannot_bypass_joint_score(self):
        self.df.side_effect = lambda a: (a * .25, a * .75)
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.run_mode()
        self.assertEqual(self.df.call_count, 2)

    def test_each_view_and_the_fused_stem_need_speech_evidence(self):
        for priors in ((.3,), (.9, .35), (.6, .55, .25)):
            self.features.side_effect = [(np.array([.7, 0]), p) for p in priors]
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                self.run_mode()

    def test_negligible_stem_stops_early(self):
        self.df.side_effect = lambda a: (a * .01, a * .99)
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.run_mode()
        self.df.assert_called_once()
        self.features.assert_not_called()

    def test_r9_fast_path_and_music_do_not_use_reverse(self):
        self.raw.return_value = np.array([.8, -.1])
        self.assertEqual(self.run_mode()[2]['route'], 'environment-deepfilter')
        self.df.assert_called_once()
        self.features.assert_not_called()
        self.raw.return_value = np.array([.8, .9])
        self.assertEqual(self.run_mode()[2]['route'], 'music-htdemucs')
        self.df.assert_called_once()
        self.ht.assert_called_once()

    def test_visibility_and_vocals_dispatch(self):
        with patch.object(h.processing, 'modes', side_effect=lambda: [{'id': h.processing.MUSIC_MODE}]):
            modes = {item['id'] for item in extraction.modes()}
            self.assertTrue({h.RESCUE_MODE, extraction.REFINED_MODE} <= modes)
            self.available.return_value = False
            self.assertFalse({h.RESCUE_MODE, extraction.REFINED_MODE} & {m['id'] for m in extraction.modes()})
        with patch.object(singing_refined, 'extract', return_value=(self.y, self.x-self.y, {'passes': 2})):
            for target in ('', 'vocals'):
                _, _, meta = extraction.separate_clip(self.x, extraction.REFINED_MODE, target)
                self.assertEqual(meta['passes'], 2)
                self.assertEqual(meta['target'], 'vocals')
                self.assertEqual(meta['method'], extraction.REFINED_MODE)
            with self.assertRaisesRegex(ValueError, 'vocals'):
                extraction.separate_clip(self.x, extraction.REFINED_MODE, 'speech')


if __name__ == '__main__':
    unittest.main()
