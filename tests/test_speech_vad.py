"""R12 speech checks. Model-free boundary tests and optional ONNX smoke test."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from voicehunter import extraction, neural_vad as nv, speech_vad as vad, speech_hybrid as h
from voicehunter.adaptive_speech import NO_SPEECH


class Frames(unittest.TestCase):
    def test_padding_context_and_state_reset(self):
        seen = []
        class Fake:
            def run(self, keys, inputs):
                seen.append(inputs)
                return np.array([[.9]]), inputs['state']+1
        x = np.full((2*vad.FRAME+1, 2), .04, 'f4')
        with patch.object(nv, 'session', return_value=Fake()):
            for _ in range(2):
                p = nv.probabilities(x)
                self.assertEqual(p.shape, (3,))
        self.assertEqual([i['state'][0, 0, 0] for i in seen], [0, 1, 2, 0, 1, 2])
        for i in [0, 3]:
            self.assertEqual(seen[i]['input'].shape, (1, 576))
            self.assertFalse(seen[i]['input'][0, :64].any())
            self.assertFalse(seen[i+2]['input'][0, 65:].any())
            np.testing.assert_array_equal(seen[i+1]['input'][0, :64], seen[i]['input'][0, -64:])
            self.assertEqual(seen[i]['sr'].item(), 16000)

    @unittest.skipUnless(find_spec('onnxruntime') and nv.WEIGHTS.is_file(), 'optional ONNX runtime')
    def test_real_model_independent_clips_and_antiphase(self):
        x = np.random.default_rng(12).normal(0, .04, (48000, 1)).astype('f4')
        a = nv.probabilities(np.hstack([x, x]))
        nv.probabilities(np.zeros((48000, 2), 'f4'))
        b = nv.probabilities(np.hstack([x, -x]))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(((a >= 0) & (a <= 1)).all())

    def test_hash_guard(self):
        with patch.object(nv, 'DIGEST', 'invalid'):
            with self.assertRaisesRegex(ValueError, 'hash'):
                nv.session.__wrapped__()


class Environment(unittest.TestCase):
    def setUp(self):
        mono = np.random.default_rng(42).normal(0, .001, 48000).astype('f4')
        self.x = np.column_stack([mono, mono])

    def test_gain_and_headroom(self):
        self.assertEqual(vad.input_gain(self.x*100), 1)
        self.assertEqual(vad.input_gain(self.x*.01), vad.MAX_GAIN)
        self.x[0, 0] = .6
        self.assertAlmostEqual(vad.input_gain(self.x), 1.5, places=5)

    def test_single_pass_reversible_gain(self):
        with patch.object(vad.music_enhancer, 'extract', side_effect=lambda x: (x*.5, x*.5)) as df, \
             patch.object(nv, 'probabilities', return_value=np.ones(32)):
            y, z, meta = vad.environment(self.x, -.5, .3, -.2)
        df.assert_called_once()
        self.assertGreater(meta['input_gain'], 1)
        np.testing.assert_allclose(df.call_args.args[0], self.x * meta['input_gain'])
        np.testing.assert_allclose(y, .5*self.x, atol=1e-8)
        np.testing.assert_allclose(y+z, self.x, atol=1e-8)
        self.assertTrue(meta['recovered'])
        self.assertAlmostEqual(meta['vocal_power_ratio'], .25)

    def test_reject_isolated_peak_narrow_tone_and_small_power(self):
        for p in (np.r_[np.ones(11), np.zeros(21)], np.full(32, .55)):
            with patch.object(nv, 'probabilities', return_value=p):
                with self.assertRaisesRegex(ValueError, NO_SPEECH):
                    vad.evidence(self.x)
        tone = np.sin(2*np.pi*500*np.arange(48000)/48000).astype('f4')
        with patch.object(nv, 'probabilities', return_value=np.r_[np.ones(16), np.zeros(16)]):
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                vad.evidence(np.column_stack([tone, tone]))
        with patch.object(vad.music_enhancer, 'extract', return_value=(self.x*.001, self.x)), \
             patch.object(nv, 'probabilities') as model:
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                vad.environment(self.x, .9, .3, -.1)
            model.assert_not_called()

    def test_modes_and_dispatch(self):
        with patch.object(h.processing, 'modes', side_effect=lambda: [{'id': h.processing.MUSIC_MODE}]), \
             patch.object(h.singing, 'available', return_value=True), \
             patch.object(h.music_enhancer, 'available', return_value=True), \
             patch.object(h.adaptive_speech, 'features', return_value=None), \
             patch.object(h.music_speech, 'load_gate', return_value={'threshold':.2}), \
             patch.object(h.music_router, 'load_router', return_value={'threshold':0.}), \
             patch.object(h.adaptive_speech, 'decision_score', side_effect=[.7, .6, -.6, -.1]), \
             patch.object(h, '_verified', return_value=(self.x, self.x*0, {'route':'music'})) as music, \
             patch.object(vad, 'environment', return_value=(self.x, self.x*0, {'route':'vad'})) as env:
            self.assertIn(h.VAD_MODE, {r['id'] for r in extraction.modes()})
            for route in ('music', 'vad'):
                meta = extraction.separate_clip(self.x, h.VAD_MODE, 'speech')[2]
                self.assertEqual(meta['route'], route)
                self.assertEqual(meta['method'], h.VAD_MODE)
            music.assert_called_once()
            env.assert_called_once()
            with patch.object(h.adaptive_speech, 'low_spatial_rank', return_value=False), \
                 patch.object(h, '_legacy', return_value='spatial'):
                self.assertEqual(h.extract(self.x, h.VAD_MODE, 'speech'), 'spatial')
            with self.assertRaisesRegex(ValueError, NO_SPEECH):
                h.extract(self.x*0, h.VAD_MODE, 'speech')
            with self.assertRaises(ValueError):
                h.extract(self.x, h.VAD_MODE, 'vocals')
