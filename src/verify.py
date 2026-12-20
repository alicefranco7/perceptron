"""Contrôles des mesures archivées. Aucun nouveau passage sur le test."""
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


def verify():
    manifest = json.loads(MANIFEST.read_text())
    for name, digest in manifest['sha256'].items():
        require(sha(ROOT/name)==digest, 'Fichier modifié depuis les mesures : '+name)
    matrix = read('confusion')
    require(len(matrix)==10 and all(sum(int(r[str(i)]) for i in range(10))==50
                                   for r in matrix), 'Matrice de confusion')
    good = sum(int(r[str(i)]) for i,r in enumerate(matrix))
    require(float(read('recognition')[0]['accuracy'])==good/5, 'Taux global')
    history = read('mnist')
    chosen = read('selected')
    require(len(history)==20 and len(chosen)==4, 'Entraînements incomplets')
    for row in chosen:
        name = row['model']
        load(ROOT/'artifacts'/f'{name}.bin')
        runs = [r for r in history if r['model']==name]
        require(len(runs)==5 and min(runs,key=lambda r:float(r['val_loss']))['epoch']==row['epoch'],
                'Sélection sur validation')
    quant = read('quantization')
    modes = [('32','fp32'), *itertools.product(['8','4','2'], ['global','layer'])]
    expected = {(seed,b,m) for seed in ['42','43','44'] for b,m in modes}
    require(len(quant)==21 and {(r['seed'],r['bits'],r['scale_mode']) for r in quant}==expected,
            'Combinaisons manquantes')
    for row in quant:
        require(row['n']=='10000' and all(0<=float(row[k])<=100 for k in ('acc_clean','acc_noisy')),
                'Accuracies')
    bench = read('bench')
    k = manifest['machine']['K']
    require(0<k<=2**24 and k & (k-1)==0 and len(bench)==360, 'Banc incomplet')
    summary = read('timing')
    require(len(summary)==12, 'Synthèse du banc')
    for bits, mode in modes[1:]:
        data = [r for r in bench if (r['bits'],r['mode'])==(bits,mode)]
        for c,p in itertools.product(range(1,4),range(1,11)):
            pair = [r for r in data if int(r['campaign'])==c and int(r['pair'])==p]
            roles = ['fp32','variant']
            require([r['role'] for r in pair]==(roles if p%2 else roles[::-1]), 'Alternance')
            for r in pair:
                require(int(r['K'])==k and float(r['ns_per_call'])==int(r['total_ns'])/k>0,
                        'Durée du lot')
        for role in roles:
            group = [r for r in data if r['role']==role]
            require(len({r['checksum'] for r in group})==1 and math.isfinite(float(group[0]['checksum'])),
                    'Somme de contrôle')
            times = [float(r['ns_per_call']) for r in group]
            stats = next(r for r in summary if (r['bits'],r['mode'],r['role'])==(bits,mode,role))
            require([float(stats[key]) for key in ('median_ns','min_ns','max_ns')]==
                    [statistics.median(times), min(times), max(times)], 'Statistiques')
    print('Archives vérifiées – 4 apprentissages, 21 combinaisons, 180 paires chronométrées.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true')
    if parser.parse_args().record:
        write_manifest()
    verify()
