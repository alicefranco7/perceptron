"""Calcul indépendant en double précision pour le contrôle 2 → 2 → 2."""
import json
import math
from src.data import ROOT

CASE = json.loads((ROOT/'configs/toy_case.json').read_text())


def sigmoid(u):
    return 1/(1+math.exp(-u))


def trace(w):
    """Ordre des 12 nombres fixé dans toy_case.json."""
    x, d = CASE['inputs'], CASE['target']
    u = [w[4+a]+sum(w[2*a+j]*x[j] for j in range(2)) for a in range(2)]
    z = [sigmoid(t) for t in u]
    v = [w[10+i]+sum(w[6+2*i+a]*z[a] for a in range(2)) for i in range(2)]
    s = [sigmoid(t) for t in v]
    loss = sum((s[i]-d[i])**2 for i in range(2))/2
    out = [(s[i]-d[i])*s[i]*(1-s[i]) for i in range(2)]
    hidden = [z[a]*(1-z[a])*sum(w[6+2*i+a]*out[i] for i in range(2)) for a in range(2)]
    gradient = ([e*p for e in hidden for p in x] + hidden
                + [e*p for e in out for p in z] + out)
    return dict(u=u, z=z, v=v, s=s, loss=loss, out=out, hidden=hidden, gradient=gradient)


def update(w, gradient, eta):
    """Les deux derniers paramètres sont aussi des biais entraînables."""
    return [value-eta*gradient[i] for i, value in enumerate(w)]


if __name__ == '__main__':
    print(json.dumps(trace(CASE['parameters']), indent=2))
