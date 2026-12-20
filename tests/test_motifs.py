import copy
import unittest
from src.data import digits
from src.motifs import target_vector, decision, evaluate, wh_step, fit_wh


class MotifTests(unittest.TestCase):
    def test_decision(self):
        self.assertEqual(decision([.5]), 1)
        self.assertEqual(decision([.49]), 0)
        self.assertEqual(decision([-2., -1., -1.]), 1)
        self.assertEqual(target_vector(2, 10), [0,0,1,0,0,0,0,0,0,0])

    def test_wh_even_when_correct(self):
        model = ([[.6, .2]], [0.])
        wh_step(model, [1, 0], 1, .01)
        self.assertAlmostEqual(model[0][0][0], .604)
        self.assertAlmostEqual(model[1][0], .004)
        self.assertEqual(model[0][0][1], .2)

    def test_loss_frozen(self):
        model = ([[0]], [0])
        self.assertEqual(evaluate(model, [([1],1), ([0],0)]), (.25, 1))
        self.assertEqual(model, ([[0]], [0]))

    def test_models(self):
        for n in (2, 10):
            data = digits()[:n]
            model, history = fit_wh(data)
            self.assertEqual(len(model[0]), 1 if n == 2 else 10)
            self.assertTrue(all(len(row) == 48 for row in model[0]))
            before = copy.deepcopy(model)
            loss, count = evaluate(model, data)
            self.assertEqual(model, before)
            if n == 2:
                self.assertLessEqual(loss, .0001)
            else:
                self.assertEqual(history[-1][0], 1000)
                self.assertGreater(loss, .0001)
                self.assertAlmostEqual(loss, .000115270982, places=10)
            self.assertTrue(all(row[1] > .0001 for row in history[:-1]))
            self.assertEqual(count, n)
            self.assertEqual(history[-1][1], loss)
