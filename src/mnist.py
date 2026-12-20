"""Orchestre les expériences sans opérations matricielles en bibliothèque."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path

from src import network as net
from src.data import ROOT, MNIST, check_mnist, mnist_noise
from src.motifs import ART, EXP, table

CFG = json.loads((ROOT/'configs/protocol.json').read_text())
SEEDS = CFG['training_seeds']
ETA = CFG['eta_candidates'][-1]


def split(prefix, start, n):
    """Les en-têtes sont vérifiés par check_mnist avant tout appel."""
    with (MNIST/f'{prefix}-images-idx3-ubyte').open('rb') as f:
        f.seek(16+784*start)
        raw = f.read(784*n)
    with (MNIST/f'{prefix}-labels-idx1-ubyte').open('rb') as f:
        f.seek(8+start)
        labels = f.read(n)
    if len(raw) != n*784 or len(labels) != n:
        raise ValueError('Partition incomplète')
    return raw, (net.U*n).from_buffer_copy(labels)


def train():
    """Un pilote et trois modèles. Aucun accès aux scores de test ici."""
    x0, y = split('train', 0, 5000)
    x1, vy = split('train', 5000, 1000)
    x, vx = net.inputs(x0), net.inputs(x1)
    rows, selected = [], []
    for seed, eta, name in [(42, CFG['eta_baseline'], 'pilot')] + [
            (s, ETA, f'seed{s}') for s in SEEDS]:
        rng = random.Random(seed)
        w = net.initialize(rng)
        order = list(range(len(y)))
        best_loss = float('inf')
        for epoch in range(1, CFG['epochs']+1):
            rng.shuffle(order)
            indices = (net.I*len(y))(*order)
            start = time.monotonic_ns()
            net.epoch(w, x, y, indices, len(y), eta)
            duration = time.monotonic_ns() - start
            loss, acc, _ = net.measure(w, x, y)
            val_loss, val_acc, _ = net.measure(w, vx, vy)
            rows.append([name, seed, eta, epoch, loss, acc, val_loss, val_acc, duration])
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best = (net.F*net.SIZE).from_buffer_copy(w)
        net.save(ART/f'{name}.bin', best)
        selected.append([name, seed, eta, best_epoch, best_loss])
        print(name, 'époque retenue', best_epoch, 'perte', best_loss, flush=True)
    table('mnist.csv', 'model seed eta epoch train_loss train_acc val_loss val_acc train_ns', rows)
    table('selected.csv', 'model seed eta epoch val_loss', selected)


def variants(w):
    """Chaque variante repart des poids gelés, sans requantification en chaîne."""
    for bits in CFG['bits'][1:]:
        for mode in CFG['scale_modes']:
            other, scales = net.variant(w, bits, mode)
            yield bits, mode, other, scales


def research():
    """Un unique passage par combinaison modèle, précision et condition."""
    raw, y = split('t10k', 0, 10000)
    noisy = mnist_noise(raw, CFG['noise_seed_mnist'])
    clean_x, noisy_x = net.inputs(raw), net.inputs(noisy)
    rows, examples, scales, drops = [], [], [], []
    for seed in SEEDS:
        w = net.load(ART/f'seed{seed}.bin')
        for bits, mode, model, scale in [(32,'fp32',w,[]), *variants(w)]:
            _, clean, pred = net.measure(model, clean_x, y)
            _, perturbed, _ = net.measure(model, noisy_x, y)
            rows.append([seed, bits, mode, clean, perturbed, len(y)])
            if bits == 32:
                reference = clean, perturbed
                examples.extend([seed, r, y[r], pred[r]] for r in range(10))
            else:
                scales.append([seed, bits, mode, *scale])
                drops.append([seed, bits, mode, round(reference[0]-clean, 2),
                              round(reference[1]-perturbed, 2)])
    table('quantization.csv', 'seed bits scale_mode acc_clean acc_noisy n', rows)
    table('examples.csv', 'seed index actual prediction', examples)
    table('scales.csv', 'seed bits scale_mode scale_w1 scale_w2', scales)
    table('drops.csv', 'seed bits scale_mode clean_pp noisy_pp', drops)
    (EXP/'noise.sha256').write_text(hashlib.sha256(noisy).hexdigest()+'\n')


def machine():
    """Métadonnées de la machine d'exécution, sans identifiant de l'hôte."""
    cpu = Path('/proc/cpuinfo').read_text().split('\n\n')[0]
    fields = dict(tuple(v.strip() for v in line.split(':',1)) for line in cpu.splitlines() if ':' in line)
    temperatures = {}
    for path in Path('/sys/class/thermal').glob('thermal_zone*/temp'):
        try:
            temperatures[path.parent.name] = path.read_text().strip()
        except OSError:
            pass
    return dict(cpu=fields.get('model name',platform.machine()), MHz=fields.get('cpu MHz'),
                thermal_mC=temperatures, os=platform.platform(), python=platform.python_version(),
                compiler=subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],
                options='-std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared -lm',
                load_1_5_15=os.getloadavg(), logical_cpus=os.cpu_count())


def bench():
    """Appariement et calibration effectués hors des lots C chronométrés."""
    settings = CFG['benchmark']
    meta = dict(start=machine(), seed=42, unit='ns', timer='CLOCK_MONOTONIC')
    raw, _ = split('t10k', 0, 10000)
    x = net.inputs(raw)
    w = net.load(ART/'seed42.bin')

    def batch(model, calls):
        checksum = ct.c_double()
        elapsed = net.batch(model, x, 10000, calls, ct.byref(checksum))
        if elapsed <= 0 or not checksum.value > 0:
            raise RuntimeError('Lot invalide')
        return elapsed, checksum.value

    batch(w, settings['warmup'])
    k = 1
    while k < settings['max_calls'] and batch(w, k)[0] < settings['min_batch_ns']:
        k *= 2
    meta['K'] = k
    rows, stats = [], []
    for bits, mode, other, _ in variants(w):
        print('Banc', bits, mode, 'K =', k, flush=True)
        models = {'fp32':w, 'variant':other}
        for model in models.values():
            batch(model, settings['warmup'])
        groups = {role:[] for role in models}
        checks = {}
        for campaign in range(1, settings['campaigns']+1):
            for pair in range(1, settings['pairs']+1):
                order = list(models) if pair%2 else list(reversed(models))
                for position, role in enumerate(order, 1):
                    ns, checksum = batch(models[role], k)
                    if checks.setdefault(role, checksum) != checksum:
                        raise ValueError('Checksum instable')
                    groups[role].append(ns/k)
                    rows.append([42,bits,mode,campaign,pair,position,role,k,ns,checksum,ns/k])
        for role, times in groups.items():
            stats.append([bits,mode,role,len(times),statistics.median(times),min(times),max(times)])
    meta['end'] = machine()
    table('bench.csv', 'seed bits mode campaign pair position role K total_ns checksum ns_per_call', rows)
    table('timing.csv', 'bits mode role n median_ns min_ns max_ns', stats)
    (EXP/'machine.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train','research','bench'])
    args = parser.parse_args()
    check_mnist()
    {'train':train, 'research':research, 'bench':bench}[args.action]()
