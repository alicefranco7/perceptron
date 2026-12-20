"""Entrées du TD. Reproduction des tirages du kit INEM, graine 2026."""
import csv
import gzip
import hashlib
import json
import random
import struct
import urllib.request
from pathlib import Path

from src.patterns import read_pattern

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MNIST = DATA / 'mnist'
NAMES = 'zero un deux trois quatre cinq six sept huit neuf'.split()
SEED_NOISE = 2026


def digits():
    """Lit les dix fichiers dans l'ordre des classes."""
    examples = []
    for i, name in enumerate(NAMES):
        x, target = read_pattern(DATA / (name + '.txt'), classes=10)
        if target != i:
            raise ValueError(f'Classe erronée pour {name}')
        examples.append((x, target))
    return examples


def noisy_copy(x, percent, rng):
    """Arrondi au plus proche et tirage sans remise."""
    if len(x) != 48 or percent not in range(101):
        raise ValueError('Motif ou pourcentage invalide')
    result = x.copy()
    for j in rng.sample(range(48), (48 * percent + 50) // 100):
        result[j] = 1 - result[j]
    return result


def noise_bank(examples, path):
    """L'ordre chiffre, pourcentage, copie reproduit le CSV fourni."""
    rng = random.Random(SEED_NOISE)
    bank = {}
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['noise_seed', 'digit', 'p', 'copy', 'flipped', 'pixels'])
        for x, digit in examples:
            for p in range(0, 101, 10):
                copies = []
                for i in range(50):
                    copy = noisy_copy(x, p, rng)
                    copies.append(copy)
                    writer.writerow([SEED_NOISE, digit, p, i, (48*p+50)//100,
                                     ''.join(map(str, copy))])
                bank[digit, p] = copies
    return bank


def read_idx(raw, count, images):
    """Valide le type, les dimensions, le nombre et la taille avant lecture."""
    header = (2051, count, 28, 28) if images else (2049, count)
    expected = struct.pack('>' + 'I'*len(header), *header)
    length = count * (784 if images else 1)
    if not raw.startswith(expected) or len(raw) != len(expected) + length:
        raise ValueError('En-tête ou taille IDX invalide')
    payload = raw[len(expected):]
    if not images and any(y > 9 for y in payload):
        raise ValueError('Étiquette hors de 0 à 9')
    return payload


def check_mnist(download=False):
    """Vérifie les quatre SHA-256 du kit et les en-têtes big-endian."""
    hashes = json.loads((ROOT / 'configs/MNIST-SHA256.json').read_text())
    MNIST.mkdir(exist_ok=True)
    for name, digest in hashes.items():
        path = MNIST / name
        if not path.exists() and download:
            url = 'https://storage.googleapis.com/cvdf-datasets/mnist/' + name + '.gz'
            with urllib.request.urlopen(url, timeout=120) as response:
                raw = gzip.decompress(response.read())
        else:
            raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f'Empreinte invalide pour {name}')
        read_idx(raw, 60000 if name.startswith('train') else 10000, 'images' in name)
        if not path.exists():
            path.write_bytes(raw)
    return hashes


def mnist_noise(raw, seed=SEED_NOISE):
    """Xorshift32 et Fisher-Yates partiel du kit, sur les pixels sans en-tête."""
    if len(raw) % 784 or not 0 < seed < 2**32:
        raise ValueError('Dimensions ou graine invalides')
    result = bytearray(raw)
    state = seed
    for start in range(0, len(raw), 784):
        ids = list(range(784))
        for j in range(78):
            state ^= (state << 13) & 0xffffffff
            state ^= state >> 17
            state ^= (state << 5) & 0xffffffff
            k = j + state % (784 - j)
            ids[j], ids[k] = ids[k], ids[j]
            pos = start + ids[j]
            result[pos] = 255 - result[pos]
    return result


if __name__ == '__main__':
    print(check_mnist(download=True))
