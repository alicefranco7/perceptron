"""Essai personnel de Runze : effet du pas eta sur Widrow-Hoff.

Voir fiches/bilan-runze.md. Apres une correction sur un exemple de n pixels
allumes, l'ecart delta = a - d du meme exemple est multiplie par
1 - eta * (n + 1). Le + 1 vient du biais.
"""

import random
import unittest

from src.data import digits
from src.motifs import evaluate, fit_wh, scores, wh_step
from src.perceptron import INITIAL_BIAS, SEED, init_weights


def start_model():
    """Memes poids de depart que fit_wh pour deux classes."""
    rng = random.Random(SEED)
    return ([init_weights(48, rng)], [INITIAL_BIAS])


def gaps_alone(digit, eta, corrections):
    """Ecarts successifs quand un seul motif est presente plusieurs fois."""
    pixels, target = digits()[digit]
    model = start_model()
    gaps = [scores(model, pixels)[0] - target]
    for _ in range(corrections):
        wh_step(model, pixels, target, eta)
        gaps.append(scores(model, pixels)[0] - target)
    return gaps


def fixed_order_loss(eta, epochs):
    """Perte apres `epochs` epoques dans l'ordre 0 puis 1, sans melange."""
    samples = digits()[:2]
    model = start_model()
    for _ in range(epochs):
        for pixels, target in samples:
            wh_step(model, pixels, target, eta)
    return evaluate(model, samples)[0]


class StepSizeTests(unittest.TestCase):
    def test_paper_gap_after_one_correction(self):
        # x = [1, 0], w = [0.2, -0.1], b = -0.5, d = 1 : delta = -1.3, n + 1 = 2
        model = ([[0.2, -0.1]], [-0.5])
        wh_step(model, [1, 0], 1, 0.01)
        gap = scores(model, [1, 0])[0] - 1
        self.assertAlmostEqual(gap, -1.3 * (1 - 0.01 * 2))  # -1.274

    def test_factor_on_one_pattern_alone(self):
        # Le 0 a 16 pixels allumes (n + 1 = 17), le 1 en a 9 (n + 1 = 10).
        for digit, eta, factor in [(0, 0.01, 0.83), (1, 0.01, 0.90), (0, 0.12, -1.04)]:
            gaps = gaps_alone(digit, eta, 5)
            for before, after in zip(gaps, gaps[1:]):
                self.assertAlmostEqual(after / before, factor)
        # Facteur nul : le 1 seul est appris en une correction a eta = 0.10.
        self.assertAlmostEqual(gaps_alone(1, 0.10, 1)[1], 0.0)
        # Facteur -1.04 : l'ecart du 0 seul grossit a chaque correction.
        gaps = gaps_alone(0, 0.12, 50)
        self.assertGreater(abs(gaps[-1]), 7 * abs(gaps[0]))  # 1.04 ** 50 = 7.1

    def test_real_loop(self):
        samples = digits()[:2]
        _, reference = fit_wh(samples)  # eta = 0.01
        _, faster = fit_wh(samples, eta=0.10)
        self.assertLessEqual(faster[-1][1], 1e-4)
        self.assertLess(faster[-1][0], reference[-1][0])
        # 17 * 0.12 > 2 pour le 0, mais la boucle sur les deux motifs converge.
        _, beyond = fit_wh(samples, eta=0.12)
        self.assertLessEqual(beyond[-1][1], 1e-4)
        with self.assertRaises(ArithmeticError):
            fit_wh(samples, eta=0.20)

    def test_shuffle_lowers_the_limit(self):
        # Meme pas 0.15 : l'ordre melange de la graine 42 diverge,
        # l'ordre fixe 0 puis 1 descend sous le seuil de perte.
        with self.assertRaises(ArithmeticError):
            fit_wh(digits()[:2], eta=0.15)
        self.assertLessEqual(fixed_order_loss(0.15, 60), 1e-4)
        # En ordre fixe, la limite est proche de 27/170 = 0.1588.
        self.assertGreater(fixed_order_loss(0.17, 60), 1e6)

    def test_absurd_step_still_stops(self):
        # Avec eta = 1e80 l'arret vient du carre dans evaluate (OverflowError),
        # avant le message de fit_wh. Les deux sont des ArithmeticError.
        self.assertTrue(issubclass(OverflowError, ArithmeticError))
        with self.assertRaises(ArithmeticError):
            fit_wh(digits()[:2], eta=1e80)


if __name__ == "__main__":
    unittest.main()
