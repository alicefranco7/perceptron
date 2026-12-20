"""Étapes 1 à 3. Les évaluations ne font aucune mise à jour."""
import csv
import json
import math
import random

from src.data import ROOT, digits, noise_bank
from src.perceptron import INITIAL_BIAS, LEARNING_RATE, SEED, compute_score, init_weights
from src.training import train, MAX_EPOCHS

EXP = ROOT / 'experiments'
ART = ROOT / 'artifacts'


def table(name, header, rows):
    """Sauvegarde les mesures brutes, avec des fins de ligne Linux."""
    with (EXP / name).open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header.split())
        writer.writerows(rows)


def target_vector(digit, outputs):
    """Une cible scalaire pour 0/1, un seul 1 pour dix classes."""
    if outputs == 1:
        return [digit]
    return [int(i == digit) for i in range(outputs)]


def scores(model, x):
    """Calcule tous les scores réels sur le même état du réseau."""
    weights, biases = model
    return [compute_score(w, b, x) for w, b in zip(weights, biases)]


def decision(values, threshold=0.5):
    """max conserve la première occurrence pour des scores égaux."""
    if len(values) == 1:
        return int(values[0] >= threshold)
    return max(range(len(values)), key=values.__getitem__)


def wh_step(model, x, digit, eta):
    """Widrow–Hoff en ligne. Chaque delta précède toute modification."""
    weights, biases = model
    before = scores(model, x)
    targets = target_vector(digit, len(before))
    deltas = [score - target for score, target in zip(before, targets)]
    for i, delta in enumerate(deltas):
        for j, pixel in enumerate(x):
            weights[i][j] -= eta * delta * pixel
        biases[i] -= eta * delta


def evaluate(model, samples):
    """Distingue les erreurs de classement de la perte quadratique."""
    total = correct = 0
    for x, digit in samples:
        values = scores(model, x)
        correct += decision(values) == digit
        for score, target in zip(values, target_vector(digit, len(values))):
            total += (score - target)**2
    return total / (2 * len(samples)), correct


def fit_wh(samples, eta=LEARNING_RATE):
    """Repart de la graine initiale et mélange comme le perceptron."""
    rng = random.Random(SEED)
    n = 1 if len(samples) == 2 else 10
    model = ([init_weights(48, rng) for _ in range(n)], [INITIAL_BIAS if n == 1 else 0.] * n)
    order = list(range(len(samples)))
    history = []
    for epoch in range(MAX_EPOCHS + 1):
        if epoch:
            rng.shuffle(order)
            for i in order:
                wh_step(model, *samples[i], eta)
        loss, correct = evaluate(model, samples)
        if not math.isfinite(loss) or loss > 1e6:
            raise ArithmeticError('Perte divergente, vérifier le gradient et le pas.')
        history.append([epoch, loss, correct, 100*correct/len(samples),
                        ''.join(map(str, order)) if epoch else ''])
        if loss <= 1e-4:
            break
    else:
        print(f'Limite de {MAX_EPOCHS} époques atteinte (L={loss:.6g})')
    return model, history


def main():
    """Partage exactement les mêmes copies entre les trois expériences."""
    samples = digits()
    (ROOT / 'build').mkdir(exist_ok=True)
    bank = noise_bank(samples, ROOT / 'build/noise.csv')
    rng = random.Random(SEED)
    w, b, history = train(init_weights(48, rng), INITIAL_BIAS, samples[:2], rng)
    if history[-1]['errors']:
        print('Limite atteinte pour le perceptron')
    table('perceptron.csv', 'epoch errors bias score0 score1 order',
          ([h['epoch'], h['errors'], h['bias'], *h['scores'], ''.join(map(str,h['order']))]
           for h in history))
    wh, binary = fit_wh(samples[:2])
    ten, multi = fit_wh(samples)
    for name, rows in [('wh', binary), ('ten', multi)]:
        table(name+'.csv', 'epoch loss correct accuracy order', rows)
    models = {'perceptron': ([w], [b]), 'wh': wh, 'ten': ten}
    (ART / 'motifs.json').write_text(json.dumps(
        dict(seed=SEED, eta=LEARNING_RATE, models=models), indent=2)+'\n')

    errors, comparison = [], []
    for name, threshold in [('perceptron', 0.), ('wh', .5)]:
        for x, digit in samples[:2]:
            score = scores(models[name], x)[0]
            prediction = decision([score], threshold)
            rates = {}
            for p in range(0, 101, 10):
                copies = bank[digit, p]
                wrong = sum(decision(scores(models[name], y), threshold) != digit for y in copies)
                rates[p] = 100 * wrong / len(copies)
                errors.append([name, digit, p, wrong, len(copies), rates[p]])
            comparison.append([name, digit, score, prediction, rates[10], rates[30], rates[50]])
    table('noise.csv', 'method digit percent errors n error_pct', errors)
    table('comparison.csv', 'method digit score prediction error10 error30 error50', comparison)

    matrix = [[0]*10 for _ in samples]
    clean = []
    for x, digit in samples:
        values = scores(ten, x)
        clean.append([digit, decision(values), *values])
        for copy in bank[digit, 10]:
            matrix[digit][decision(scores(ten, copy))] += 1
    table('clean.csv', 'digit prediction ' + ' '.join(f's{i}' for i in range(10)), clean)
    table('confusion.csv', 'actual ' + ' '.join(map(str, range(10))),
          ([i, *row] for i, row in enumerate(matrix)))
    correct = sum(matrix[i][i] for i in range(10))
    table('recognition.csv', 'correct n accuracy', [[correct, 500, correct/5]])


if __name__ == '__main__':
    main()
