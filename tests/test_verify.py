"""Chaque controle des archives accepte les mesures et refuse une retouche."""

import copy
import unittest

from src import verify


def edited(rows, index, **changes):
    """Copie des lignes avec une seule ligne modifiee."""
    result = copy.deepcopy(rows)
    result[index].update(changes)
    return result


class ArchiveTests(unittest.TestCase):
    def test_archives_pass(self):
        verify.check_motifs(verify.read('perceptron'), verify.read('wh'), verify.read('ten'))
        verify.check_noise(verify.read('noise'), verify.read('comparison'))
        verify.check_confusion(verify.read('confusion'), verify.read('recognition'))
        verify.check_training(verify.read('mnist'), verify.read('selected'))
        verify.check_quantization(verify.read('quantization'))
        verify.check_drops(verify.read('quantization'), verify.read('drops'))
        verify.check_scales(verify.read('scales'))

    def test_motifs_stop_reason(self):
        perceptron, wh, ten = (verify.read(n) for n in ('perceptron', 'wh', 'ten'))
        for rows in ((edited(perceptron, -1, errors='1'), wh, ten),
                     (perceptron, edited(wh, -1, loss='0.001'), ten),
                     (perceptron, wh[:-1], ten),
                     (perceptron, wh, ten[:-1]),
                     (perceptron, wh, edited(ten, -1, correct='9'))):
            with self.assertRaises(ValueError):
                verify.check_motifs(*rows)

    def test_noise_and_comparison(self):
        noise, comparison = verify.read('noise'), verify.read('comparison')
        for rows in ((noise[:-1], comparison),
                     (edited(noise, 0, error_pct='2.0'), comparison),
                     (noise, edited(comparison, 1, error10='4.0'))):
            with self.assertRaises(ValueError):
                verify.check_noise(*rows)

    def test_confusion_and_rate(self):
        matrix, recognition = verify.read('confusion'), verify.read('recognition')
        moved = edited(matrix, 6, **{'6': '40', '8': '7'})  # une copie deplacee
        verify.check_confusion(moved, edited(recognition, 0, correct='407', accuracy='81.4'))
        for rows in ((moved, recognition),
                     (edited(matrix, 6, **{'6': '40'}), recognition)):
            with self.assertRaises(ValueError):
                verify.check_confusion(*rows)

    def test_validation_choice(self):
        history, chosen = verify.read('mnist'), verify.read('selected')
        for rows in ((history[:-1], chosen),
                     (history, edited(chosen, 1, epoch='4')),
                     (history, edited(chosen, 1, val_loss='0.05'))):
            with self.assertRaises(ValueError):
                verify.check_training(*rows)

    def test_drops_follow_accuracies(self):
        quant, drops = verify.read('quantization'), verify.read('drops')
        # Graine 42, 4 bits, echelle globale : 92.45 - 90.73 = 1.72 point.
        row = next(r for r in drops if (r['seed'], r['bits'], r['scale_mode']) == ('42', '4', 'global'))
        self.assertEqual(float(row['clean_pp']), 1.72)
        for rows in ((quant, edited(drops, 2, clean_pp='0.72')),
                     (edited(quant, 0, acc_noisy='82.24'), drops),
                     (quant, drops[:-1])):
            with self.assertRaises(ValueError):
                verify.check_drops(*rows)
        with self.assertRaises(ValueError):
            verify.check_quantization(quant[:-1])

    def test_scales(self):
        scales = verify.read('scales')
        self.assertEqual(scales[0]['scale_mode'], 'global')
        for rows in (edited(scales, 0, scale_w2='0.5'),
                     edited(scales, 1, scale_w1='0'),
                     scales[1:]):
            with self.assertRaises(ValueError):
                verify.check_scales(rows)

    def test_bench(self):
        bench, summary = verify.read('bench'), verify.read('timing')
        k = int(bench[0]['K'])
        verify.check_bench(bench, summary, k)
        for rows in ((edited(bench, 0, role='variant'), summary, k),
                     (edited(bench, 0, total_ns='1'), summary, k),
                     (bench, edited(summary, 0, median_ns='1.0'), k),
                     (bench, summary, 2*k),
                     (bench[:-1], summary, k)):
            with self.assertRaises(ValueError):
                verify.check_bench(*rows)


if __name__ == "__main__":
    unittest.main()
