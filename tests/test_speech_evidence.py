"""R11 environmental decision boundaries, independently of model weights."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voicehunter import extraction, singing_guarded, speech_evidence as ev, speech_hybrid as h
from voicehunter.adaptive_speech import NO_SPEECH


class EvidenceTests(unittest.TestCase):
    def stub(self, namespace, method, value):
        replacement = patch.object(namespace, method, return_value=value)
        self.addCleanup(replacement.stop)
        return replacement.start()

    def setUp(self):
        signal = np.random.default_rng(11).normal(0, .1, 48000).astype('f4')
        self.x = np.column_stack((signal, signal))
        self.stub(h.music_speech, 'load_gate', dict(threshold=.2, coefficients=np.array([1., 0.]), bias=0.))
        self.stub(h.music_router, 'load_router', dict(threshold=0., coefficients=np.array([0., 1.]), bias=0.))
        self.stub(h.music_enhancer, 'available', True)
        self.installed = self.stub(h.singing, 'available', True)
        self.raw = self.stub(h.adaptive_speech, 'features', np.array([-.8, -.6]))
        self.enhanced = self.stub(h.adaptive_speech, 'features_and_prior', (np.array([.4, 0.]), .5))
        self.df = self.stub(h.music_enhancer, 'extract', None)
        self.df.side_effect = lambda a: (.02*a, .98*a)
        self.ht = self.stub(h.singing, 'extract', (self.x, self.x*0))
        self.buzz = self.stub(ev, '_buzz', .01)
        self.activity = self.stub(ev, '_activity', (.5, .7))

    def extract(self, mode=h.EVIDENCE_MODE):
        return extraction.separate_clip(self.x, mode, 'speech')

    def test_restore_weak_consistent_speech(self):
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.extract(h.RESCUE_MODE)
        self.df.reset_mock()
        y, z, meta = self.extract()
        self.assertEqual(meta['route'], 'environment-consensus')
        self.assertEqual(meta['method'], 'speech-evidence')
        self.assertEqual(self.df.call_count, 2)
        np.testing.assert_allclose(y, self.x * .02)
        np.testing.assert_allclose(y+z, self.x, atol=1e-7)

    def test_buzz_plus_sustained_spectrum_blocks_high_score(self):
        self.raw.return_value = np.array([.8, -.2])
        self.buzz.return_value = .8
        self.activity.return_value = (.9, .97)
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.extract()
        self.assertEqual(self.extract(h.RESCUE_MODE)[2]['route'], 'environment-deepfilter')
        self.activity.return_value = (.75, .65)
        self.assertEqual(self.extract()[2]['route'], 'environment-deepfilter')

    def test_no_second_pass_for_isolated_or_negligible_sound(self):
        self.activity.return_value = (.02, .6)
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.extract()
        self.df.assert_called_once()
        self.df.side_effect = lambda a: (a*.001, a*.999)
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.extract()
        self.assertEqual(self.activity.call_count, 1)

    def test_inconsistent_reverse_requires_strong_forward(self):
        self.df.side_effect = lambda a: (.05*self.x, a-.05*self.x)
        with self.assertRaisesRegex(ValueError, NO_SPEECH):
            self.extract()
        self.enhanced.return_value = (np.array([.8, 0.]), .95)
        y, z, meta = self.extract()
        self.assertEqual(meta['route'], 'environment-forward')
        np.testing.assert_array_equal(y, self.x*.05)
        np.testing.assert_allclose(y+z, self.x, atol=1e-7)

    def test_r10_verification_reuses_fully_aligned_reverse(self):
        self.df.side_effect = lambda a: (.06*a, .94*a)
        self.assertEqual(self.extract()[2]['route'], 'environment-bidirectional')
        self.assertEqual(self.df.call_count, 2)

    def test_preserve_music_and_spatial_dispatch(self):
        self.raw.return_value = np.array([.7, .6])
        self.assertEqual(self.extract()[2]['route'], 'music-htdemucs')
        self.ht.assert_called_once()
        self.df.assert_not_called()
        self.buzz.assert_not_called()
        with patch.object(h.adaptive_speech, 'low_spatial_rank', return_value=False), \
             patch.object(h.processing, 'separate_clip', return_value=(self.x, self.x*0, {'route':'spatial'})):
            self.assertEqual(self.extract()[2]['route'], 'spatial')

    def test_mode_visibility_and_singing_target(self):
        with patch.object(h.processing, 'modes', side_effect=lambda: [{'id': h.processing.MUSIC_MODE}]):
            expected = {h.EVIDENCE_MODE, extraction.GUARDED_MODE}
            self.assertTrue(expected <= {r['id'] for r in extraction.modes()})
            self.installed.return_value = False
            self.assertFalse(expected & {r['id'] for r in extraction.modes()})
        with patch.object(singing_guarded, 'extract', return_value=(self.x, self.x*0, {'passes':2})):
            info = extraction.separate_clip(self.x, 'singing-guarded')[2]
            self.assertEqual((info['method'], info['target']), ('singing-guarded', 'vocals'))
            with self.assertRaisesRegex(ValueError, 'vocals'):
                extraction.separate_clip(self.x, 'singing-guarded', 'speech')


class SpectralTests(unittest.TestCase):
    def test_stationary_tone_and_silence(self):
        t = np.arange(48000) / 48000
        y = np.sin(2*np.pi*350*t).astype('f4')
        anti = np.column_stack((y, -y))
        np.testing.assert_array_equal(ev._guide(anti), y)
        active, steady = ev._activity(anti)
        self.assertEqual(active, 1.)
        self.assertGreater(steady, .999)
        self.assertEqual(ev._activity(anti*0), (0., 1.))


if __name__ == '__main__':
    unittest.main()
