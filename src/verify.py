"""Contrôles des mesures archivées. Aucun nouveau passage sur le test.

Chaque fonction check_* reçoit des lignes déjà lues (listes de dictionnaires)
et lève ValueError au premier écart. Elles se testent donc sans fichier.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
import subprocess
from src.data import ROOT, check_mnist
from src.network import load

EXP = ROOT/'experiments'
MANIFEST = EXP/'manifest.json'
SEEDS = ['42', '43', '44']
VARIANTS = list(itertools.product(['8', '4', '2'], ['global', 'layer']))
LOSS_TARGET = 1e-4
MAX_EPOCHS = 1000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    with (EXP/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_manifest():
    """À appeler après la campagne complète dans un dépôt Git."""
    paths = [*ROOT.glob('data/*.txt'), *ROOT.glob('configs/*.json'), *ROOT.glob('artifacts/*'),
             *ROOT.glob('tests/reference/*.bin'), *ROOT.glob('experiments/*.csv'),
             *ROOT.glob('figures/*.png'), ROOT/'src/mlp.c', ROOT/'src/network.py',
             ROOT/'src/mnist.py', ROOT/'src/motifs.py', ROOT/'src/data.py', ROOT/'src/toy.py',
             EXP/'toy.json', EXP/'machine.json', EXP/'noise.sha256']
    info = {
        'commit': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'protocol': json.loads((ROOT/'configs/protocol.json').read_text()),
        'patterns': dict(seed=42, eta=.01, bias=-.5, max_epochs=1000, loss_target=.0001),
        'mnist_eta': .3, 'machine': json.loads((EXP/'machine.json').read_text()),
        'mnist_sha256': check_mnist(), 'noise_mnist_sha256': (EXP/'noise.sha256').read_text().strip(),
        'noise_patterns_sha256': sha(ROOT/'build/noise.csv'),
        'binary_sha256': {'build/mlp.so': sha(ROOT/'build/mlp.so')},
        'sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths) if p.is_file()}
    }
    MANIFEST.write_text(json.dumps(info,indent=2)+'\n')


def check_files(manifest):
    """Chaque fichier du manifeste a encore l'empreinte du jour des mesures."""
    for name, digest in manifest['sha256'].items():
        require(sha(ROOT/name) == digest, 'Fichier modifié depuis les mesures : '+name)


def check_motifs(perceptron, wh, ten):
    """Les trois apprentissages sur motifs s'arrêtent pour la raison annoncée."""
    require(perceptron[-1]['errors'] == '0'
            and all(int(r['errors']) > 0 for r in perceptron[:-1]),
            'Perceptron : arrêt à la première époque sans erreur')
    require(float(wh[-1]['loss']) <= LOSS_TARGET
            and all(float(r['loss']) > LOSS_TARGET for r in wh[:-1]),
            'Widrow–Hoff : arrêt au premier passage sous le seuil de perte')
    require(int(ten[-1]['epoch']) == MAX_EPOCHS and ten[-1]['correct'] == '10'
            and all(float(r['loss']) > LOSS_TARGET for r in ten),
            'Dix classes : limite des époques avec dix décisions justes')


def check_noise(noise, comparison):
    """44 mesures de 50 copies, reprises telles quelles dans la comparaison."""
    levels = [str(p) for p in range(0, 101, 10)]
    expected = set(itertools.product(['perceptron', 'wh'], ['0', '1'], levels))
    keys = [(r['method'], r['digit'], r['percent']) for r in noise]
    require(len(noise) == 44 and set(keys) == expected, 'Niveaux de bruit manquants')
    rate = {}
    for key, r in zip(keys, noise):
        require(r['n'] == '50' and float(r['error_pct']) == 100*int(r['errors'])/50,
                'Taux d\'erreur au bruit')
        rate[key] = float(r['error_pct'])
    require(len(comparison) == 4, 'Comparaison des deux règles')
    for r in comparison:
        for percent in ('10', '30', '50'):
            require(float(r['error'+percent]) == rate[r['method'], r['digit'], percent],
                    'Comparaison différente des mesures de bruit')


def check_confusion(matrix, recognition):
    """Dix lignes de 50 copies. Le taux global vient de la diagonale."""
    require(len(matrix) == 10 and all(sum(int(r[str(i)]) for i in range(10)) == 50
                                      for r in matrix), 'Matrice de confusion')
    good = sum(int(r[str(i)]) for i, r in enumerate(matrix))
    require(len(recognition) == 1 and int(recognition[0]['correct']) == good
            and recognition[0]['n'] == '500' and float(recognition[0]['accuracy']) == good/5,
            'Taux global')


def check_training(history, chosen):
    """Quatre apprentissages de cinq époques, choix au minimum de validation."""
    require(len(history) == 20 and len(chosen) == 4, 'Entraînements incomplets')
    for row in chosen:
        runs = [r for r in history if r['model'] == row['model']]
        require(len(runs) == 5, 'Entraînements incomplets')
        best = min(runs, key=lambda r: float(r['val_loss']))
        require(best['epoch'] == row['epoch']
                and float(best['val_loss']) == float(row['val_loss']),
                'Sélection sur validation')


def check_quantization(quant):
    """21 combinaisons, chacune mesurée sur les 10 000 images de test."""
    modes = [('32', 'fp32'), *VARIANTS]
    expected = {(seed, bits, mode) for seed in SEEDS for bits, mode in modes}
    require(len(quant) == 21
            and {(r['seed'], r['bits'], r['scale_mode']) for r in quant} == expected,
            'Combinaisons manquantes')
    for row in quant:
        require(row['n'] == '10000'
                and all(0 <= float(row[k]) <= 100 for k in ('acc_clean', 'acc_noisy')),
                'Accuracies')


def check_drops(quant, drops):
    """Chaque perte en points est l'écart au FP32 de la même graine."""
    acc = {(r['seed'], r['bits'], r['scale_mode']): r for r in quant}
    require(len(drops) == 18, 'Pertes en points incomplètes')
    for row in drops:
        reference = acc[row['seed'], '32', 'fp32']
        variant = acc[row['seed'], row['bits'], row['scale_mode']]
        for key, column in (('acc_clean', 'clean_pp'), ('acc_noisy', 'noisy_pp')):
            expected = round(float(reference[key])-float(variant[key]), 2)
            require(float(row[column]) == expected, 'Perte en points différente du test')


def check_scales(scales):
    """Un pas positif par matrice. En mode global, les deux pas sont égaux."""
    expected = {(seed, bits, mode) for seed in SEEDS for bits, mode in VARIANTS}
    require(len(scales) == 18
            and {(r['seed'], r['bits'], r['scale_mode']) for r in scales} == expected,
            'Échelles manquantes')
    for row in scales:
        first, second = float(row['scale_w1']), float(row['scale_w2'])
        require(first > 0 and second > 0, 'Échelle non positive')
        require(row['scale_mode'] == 'layer' or first == second, 'Échelle globale')


def check_bench(bench, summary, k):
    """Paires alternées, même K, sommes de contrôle stables, statistiques."""
    require(0 < k <= 2**24 and k & (k-1) == 0 and len(bench) == 360, 'Banc incomplet')
    require(len(summary) == 12, 'Synthèse du banc')
    roles = ['fp32', 'variant']
    for bits, mode in VARIANTS:
        data = [r for r in bench if (r['bits'], r['mode']) == (bits, mode)]
        for campaign, pair in itertools.product(range(1, 4), range(1, 11)):
            lots = [r for r in data
                    if int(r['campaign']) == campaign and int(r['pair']) == pair]
            # Le premier lot alterne : référence d'abord aux paires impaires.
            require([r['role'] for r in lots] == (roles if pair % 2 else roles[::-1]),
                    'Alternance')
            for r in lots:
                require(int(r['K']) == k and float(r['ns_per_call']) == int(r['total_ns'])/k > 0,
                        'Durée du lot')
        for role in roles:
            group = [r for r in data if r['role'] == role]
            require(len({r['checksum'] for r in group}) == 1
                    and math.isfinite(float(group[0]['checksum'])), 'Somme de contrôle')
            times = [float(r['ns_per_call']) for r in group]
            stats = next(r for r in summary if (r['bits'], r['mode'], r['role']) == (bits, mode, role))
            require([float(stats[key]) for key in ('median_ns', 'min_ns', 'max_ns')] ==
                    [statistics.median(times), min(times), max(times)], 'Statistiques')


def verify():
    manifest = json.loads(MANIFEST.read_text())
    check_files(manifest)
    check_motifs(read('perceptron'), read('wh'), read('ten'))
    check_noise(read('noise'), read('comparison'))
    check_confusion(read('confusion'), read('recognition'))
    chosen = read('selected')
    check_training(read('mnist'), chosen)
    for row in chosen:
        load(ROOT/'artifacts'/f"{row['model']}.bin")
    quant = read('quantization')
    check_quantization(quant)
    check_drops(quant, read('drops'))
    check_scales(read('scales'))
    check_bench(read('bench'), read('timing'), manifest['machine']['K'])
    print('Archives vérifiées – 4 apprentissages, 21 combinaisons, 180 paires chronométrées.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true')
    if parser.parse_args().record:
        write_manifest()
    verify()
