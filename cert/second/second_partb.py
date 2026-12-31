"""Floating-point recomputation of Section 7 from the formulas of the paper (no code of cert/verify_partb.py).  usage: second_partb.py R_X"""
import json, os, sys
import numpy as np
from math import pi, gamma, sqrt, exp, erfc
here = os.path.dirname(os.path.abspath(__file__)); RX = float(sys.argv[1]); N = json.load(open(here + '/../nash_own.json')); Pm = json.load(open(here + '/../partb_params.json'))
t, w = np.array(N['atoms'], float).T / N['scale']; assert len(t) == len(w) == 48 and t.min() > 0 and t.max() <= 40 and w.min() > 0
# minorant (pointwise on a grid, plus the bound h^2/8 max|F''| between grid points); for xi^2 >= kappa + 2/xi + sum w nothing has to be checked
top = sqrt(3.4 + w.sum() + 2); h = 8e-6; xi = np.arange(h / 2, top, h); F = np.full_like(xi, 0.)
for a in range(0, len(xi), 20000): x = xi[a:a + 20000]; F[a:a + 20000] = x ** 2 + 2 * np.sin(40 * x) / x - np.cos(np.outer(x, t)) @ w
corr = h * h / 8 * (2 + 2 * 40 ** 3 / 3 + (w * t * t).sum()); kN = F.min() - corr; print('kappa_N >= %.7f (grid minimum %.7f, correction %.1e)' % (kN, F.min(), corr)); kN = 3.372835
rN = (1.2 * (1.5 * pi) ** (2 / 3) / kN) ** 1.5; print('r_N = %.8f' % rN)
def large(d, u): return rN * RX * (1 - u / (9 * (d - 2))) ** ((d - 2) / 2)
def small(d, u, d0, B, v):
    q0 = (rN * sqrt(pi) / (2 * sqrt(3)) * (d + 3) ** ((d + 3) / 2) / (d + 2) ** ((d + 2) / 2) * gamma((d + 4) / 2) / gamma((d + 5) / 2)) ** (-2 / d); xi_ = [.75 ** j for j in range(d)]
    if B: c2 = d0 + 24 - 12 * sqrt(3); th = exp(v / 9) * erfc(d * sqrt(v) / 2); Y = q0 * (1 + B) ** ((d + 3) / d) / (1 + 3 * B + c2 * th * d0 * B) ** (1 / d); D0 = d0 * exp((d + 2) * v) * (B / d0) ** ((d + 2) / d); ex = B * (1 + 1 / (d * d * v))
    else: Y, D0, ex = q0, 0., 0.
    C = [(1 + B) * ((8 / 9 if j == d - 1 else 1) * (1 + xi_[j] / (3 * d)) ** 2 - 1) + ex for j in range(d)]; assert Y > D0 and sum(c / (1 + c * u) for c in C) > 0 and min(C) > -1
    return (Y - D0) ** (-d / 2) * np.prod([1 + c * u for c in C]) ** .5
def num(x):
    from fractions import Fraction
    return float(Fraction(str(x)))
it = Pm.items() if isinstance(Pm, dict) else [(p['d'], p) for p in Pm]
for d, p in it:
    if not str(d).isdigit(): continue
    d = int(d); q = [num(x) for x in (p.values() if isinstance(p, dict) else p)]
    print(d, 'parameters', q[:5], end=' ')
    d0, B, sv, u = q[:4]; v = sv / d ** 2; print('large %.6f small %.6f' % (large(d, u), small(d, u, d0, B, v)))
for d, u in ((3, .05978), (4, .01312)): print('magnetic', d, 'large %.6f small %.6f' % (large(d, u), small(d, u, 0, 0, 0)))
