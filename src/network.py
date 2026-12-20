"""Interface Python du noyau C. L'ordre des paramètres suit INEMMLP1."""
import ctypes as ct
import math
import random
import struct
import sys
from src.data import ROOT

D, H, O = 784, 100, 10
SIZE = D*H + H + H*O + O
HEADER = struct.pack('<8s3I', b'INEMMLP1', D, H, O)
F, I, U = ct.c_float, ct.c_int, ct.c_uint8
FP, IP, UP = map(ct.POINTER, (F, I, U))
if sys.byteorder != 'little':
    raise RuntimeError('Le format binaire requiert ici un hôte little-endian.')
lib = ct.CDLL(str(ROOT/'build/mlp.so'))


def bind(name, result, *args):
    """Fixe les types C pour éviter les conversions implicites de ctypes."""
    function = getattr(lib, name)
    function.argtypes, function.restype = args, result
    return function


forward = bind('forward', None, FP, FP, FP, FP, I, I, I)
step = bind('mlp_step', None, FP, FP, I, F, I, I, I)
epoch = bind('epoch', None, FP, FP, UP, IP, I, F)
normalize = bind('normalize', None, UP, FP, I)
evaluate = bind('evaluate', ct.c_double, FP, FP, UP, I, UP)
quantize = bind('quantize', None, FP, I, I, FP)
reconstruct = bind('reconstruct', F, F, F, I)
batch = bind('batch', ct.c_int64, FP, FP, I, I, ct.POINTER(ct.c_double))


def initialize(rng: random.Random):
    """Deux tirages uniformes d'amplitudes différentes, biais nuls."""
    values = []
    for inputs, outputs in ((D, H), (H, O)):
        limit = 1/math.sqrt(inputs)
        values.extend(rng.uniform(-limit, limit) for _ in range(inputs*outputs))
        values.extend([0.]*outputs)
    return (F*SIZE)(*values)


def load(path):
    """Refuse une dimension, une taille ou un paramètre invalide."""
    raw = path.read_bytes()
    if not raw.startswith(HEADER) or len(raw) != len(HEADER)+4*SIZE:
        raise ValueError('Format de poids invalide')
    w = (F*SIZE).from_buffer_copy(raw, len(HEADER))
    if not all(map(math.isfinite, w)):
        raise ValueError('Poids non fini')
    return w


def save(path, w):
    """Contrôle le rechargement bit pour bit, y compris les biais."""
    path.write_bytes(HEADER+bytes(w))
    if bytes(load(path)) != bytes(w):
        raise ValueError('Rechargement incorrect')


def inputs(raw):
    """Transforme des octets en une suite de vecteurs FP32."""
    if not raw or len(raw) % D:
        raise ValueError('Image incomplète')
    values = (F*len(raw))()
    normalize((U*len(raw)).from_buffer_copy(raw), values, len(raw)//D)
    return values


def measure(w, x, y):
    """Une évaluation figée, avec ses prédictions individuelles."""
    if len(w) != SIZE or len(x) != D*len(y) or not y:
        raise ValueError('Dimensions incompatibles')
    predictions = (U*len(y))()
    loss = evaluate(w, x, y, len(y), predictions)
    if not math.isfinite(loss):
        raise ArithmeticError('Perte non finie')
    correct = sum(a == b for a,b in zip(predictions, y))
    return loss, 100*correct/len(y), predictions


def variant(w, bits, mode):
    """Travaille sur une copie de la référence et renvoie les deux pas."""
    if len(w) != SIZE or bits not in (2,4,8) or mode not in ('global','layer'):
        raise ValueError('Quantification invalide')
    result, scales = (F*SIZE).from_buffer_copy(w), (F*2)()
    quantize(result, bits, int(mode == 'layer'), scales)
    return result, list(scales)
