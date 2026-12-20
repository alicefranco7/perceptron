import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from src import network as net
from src.toy import CASE, trace, update
from tests.reference import debug_update
from tests.reference.gradient_check import check_gradient, gradients_from_step

REF = Path(__file__).parent/'reference'


class NetworkTests(unittest.TestCase):
    def test_paper_and_c(self):
        w = CASE['parameters']
        result = trace(w)
        x = (net.F*2)(*CASE['inputs'])
        z, s = (net.F*2)(), (net.F*2)()
        params = (net.F*12)(*w)
        net.forward(params, x, z, s, 2, 2, 2)
        for actual, expected in zip(list(z)+list(s), result['z']+result['s']):
            self.assertAlmostEqual(actual, expected, places=6)
        net.step(params, x, 0, .3, 2, 2, 2)
        for actual, expected in zip(params, update(w, result['gradient'], .3)):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_numerical_gradient_and_debug(self):
        def check(rule):
            def gradient(w):
                return gradients_from_step(w, lambda t, eta: rule(t, trace(t)['gradient'], eta))
            return check_gradient(CASE['parameters'], lambda w: trace(w)['loss'], gradient)
        self.assertEqual([r['index'] for r in check(debug_update.update) if not r['passed']], [10,11])
        self.assertTrue(all(r['passed'] for r in check(update)))

    def test_golden(self):
        cases = json.loads((REF/'golden.json').read_text())
        self.assertEqual(len(cases), 9)
        for case in cases:
            w = net.load(REF/f"seed{case['seed']}.bin")
            z, s = (net.F*net.H)(), (net.F*net.O)()
            net.forward(w, net.inputs(bytes(case['pixels'])), z, s, net.D, net.H, net.O)
            self.assertEqual(len(case['outputs']), 10)
            for value, expected in zip(s, case['outputs']):
                self.assertLessEqual(abs(value-expected), 1e-5+1e-4*abs(expected))

    def test_io(self):
        w = net.initialize(random.Random(42))
        self.assertEqual(len(w), 79510)
        self.assertEqual(list(w[78400:78500]), [0.]*100)
        self.assertEqual(list(w[-10:]), [0.]*10)
        self.assertLessEqual(max(map(abs,w[:78400])), 1/28)
        self.assertLessEqual(max(map(abs,w[78500:])), .1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'model.bin'
            net.save(p, w)
            self.assertEqual(p.stat().st_size, 318060)
            p.write_bytes(p.read_bytes()[1:])
            with self.assertRaises(ValueError):
                net.load(p)
            w[0] = math.nan
            with self.assertRaises(ValueError):
                net.save(p, w)

    def test_quantization(self):
        for v, expected in [(-1.5,-2), (-.5,-1), (.5,1), (1.5,2), (10,7), (-10,-7)]:
            self.assertEqual(net.reconstruct(v, 1, 7), expected)
        w = (net.F*net.SIZE)()
        w[78400], w[-1] = 9, -10
        self.assertEqual(net.variant(w, 4, 'layer')[1], [1,1])
        w[0], w[78500] = 2., .5
        a, scales = net.variant(w, 2, 'global')
        self.assertEqual(scales, [2,2])
        self.assertEqual(a[78500], 0.)
        b, scales = net.variant(w, 2, 'layer')
        self.assertEqual(scales, [2,.5])
        self.assertEqual(b[78500], .5)
        self.assertEqual((a[78400], b[-1]), (9,-10))

    def test_frozen_and_normalized(self):
        x = net.inputs(bytes([0,255])*392)
        self.assertEqual(x[:2], [0.,1.])
        w = (net.F*net.SIZE)()
        before = bytes(w)
        loss, acc, pred = net.measure(w,x,(net.U*1)(0))
        self.assertEqual((loss, acc, pred[0]), (1.25, 100, 0))
        self.assertEqual(bytes(w), before)

    def test_epoch_calls_our_step(self):
        # Exercer aussi l'appel interne depuis la bibliothèque partagée.
        w = net.initialize(random.Random(42))
        ref = (net.F*net.SIZE).from_buffer_copy(w)
        x = net.inputs(bytes([100])*784)
        net.epoch(w, x, (net.U*1)(3), (net.I*1)(0), 1, .3)
        net.step(ref, x, 3, .3, net.D, net.H, net.O)
        self.assertEqual(bytes(w), bytes(ref))
