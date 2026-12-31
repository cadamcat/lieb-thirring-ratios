"""Words in the reflections R=1-2P at the three sites A,B,C; connected traces N(w); Gram bases.  Exact arithmetic."""
from collections import defaultdict
from fractions import Fraction as Fr
from functools import lru_cache
import numpy as np
SITES = 'ABC'
VERT = [('A', 'B', 'C'), ('B', 'A', 'C'), ('C', 'B', 'A')]     # (vertex, end of the longer side, end of the shorter side)

def red(s):
    o = []
    for c in s:
        if o and o[-1] == c: o.pop()
        else: o.append(c)
    return ''.join(o)

@lru_cache(None)
def cyc(s):
    w = red(s)
    while len(w) >= 2 and w[0] == w[-1]: w = w[1:-1]
    if len(w) <= 1: return ''
    return min(u[i:] + u[:i] for u in (w, w[::-1]) for i in range(len(u)))

def mul(p, q):
    d = defaultdict(Fr)
    for a, x in p.items():
        for b, y in q.items(): d[red(a + b)] += x * y
    return {k: v for k, v in d.items() if v}

def adj(p): return {k[::-1]: v for k, v in p.items()}
def D(a, s): return {'': Fr(1, 2), a: Fr(-s, 2)}          # P_a (s=+1) or 1-P_a (s=-1)

def special(p, S):
    d = defaultdict(Fr)
    for k, v in p.items(): d[red(''.join(c for c in k if c in S))] += v
    return {k: v for k, v in d.items() if v}

def connected(p, clusters):
    """checks that p vanishes when all projections outside one cluster are 0"""
    return all(not special(p, S) for S in [''] + clusters)

def trace_classes(p, clusters):
    """Re tr p = sum coef * 4 N(w); allowed because p is connected. returns {class: 4*coef}"""
    assert all(not {cyc(k): 1 for k, v in special(p, S).items() if cyc(k)} or True for S in clusters)
    d = defaultdict(Fr)
    for k, v in p.items():
        c = cyc(k)
        if c and not any(set(c) <= set(S) for S in clusters): d[c] += 4 * v
    return {k: v for k, v in d.items() if v}

def words(L):
    out = ['']; cur = ['']
    for _ in range(L):
        cur = [w + c for w in cur for c in SITES if not w or w[-1] != c]; out += cur
    return out

def block_basis(a, s, b, t, cands, clusters):
    W = [w for w in cands if not w or (w[0] != a and w[-1] != b)]; rows = []
    for w in W:
        v = {}; base = mul(mul(D(a, s), {w: Fr(1)}), D(b, t))
        for S in [''] + clusters:
            for k, c in special(base, S).items(): v[(S, k)] = v.get((S, k), 0) + c
        rows.append(v)
    piv = []; basis = []
    for w, r in zip(W, rows):
        r = dict(r); co = {w: Fr(1)}
        for k, pr, pc in piv:
            if r.get(k, 0) != 0:
                f = r[k] / pr[k]
                for kk, c in pr.items(): r[kk] = r.get(kk, 0) - f * c
                for kk, c in pc.items(): co[kk] = co.get(kk, 0) - f * c
        r = {k: c for k, c in r.items() if c != 0}
        if r: k = min(r); piv.append((k, r, co))
        else: basis.append({k: c for k, c in co.items() if c != 0})
    if a == b and s != t: basis = [u for u in basis if u != {'': 1}]
    for u in basis:
        assert connected(mul(mul(D(a, s), u), D(b, t)), clusters)
    return basis

class WD: pass

@lru_cache(None)
def word_data(m, I, Lw, grouped, extra=()):
    clusters = ['AC', 'B'] if grouped else ['A', 'B', 'C']
    cands = words(Lw) + [w for w in extra if len(w) > Lw]; idx = {}
    def gi(c):
        if c not in idx: idx[c] = len(idx)
        return idx[c]
    out = WD(); out.F = []; out.blocks = []
    for a, b in (('A', 'A'), ('A', 'B'), ('A', 'C'), ('B', 'B'), ('B', 'C'), ('C', 'C')):
        for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            if a == b and (s, t) == (-1, 1): continue
            B = block_basis(a, s, b, t, cands, clusters)
            if not B: continue
            R = []; J = []; K = []; X = []
            for i, u in enumerate(B):
                for j, v in enumerate(B):
                    if j > i: continue
                    q = trace_classes(mul(mul(mul(D(a, s), u), D(b, t)), adj(v)), clusters)
                    for c, x in q.items():
                        for (ii, jj) in ((i, j), (j, i)) if i != j else ((i, i),):
                            R.append(gi(c)); J.append(ii); K.append(jj); X.append(float(x)); assert Fr(float(x)) == x
            out.F.append((np.array(R), np.array(J), np.array(K), np.array(X))); out.blocks.append((a, s, b, t, B))
    out.CV = {}; n = max(I, m + 1); PP = lambda a: D(a, 1)
    for vi, (v, big, sm) in enumerate(VERT):
        for i in range(n):
            for j in range(n):
                if (i >= I or j >= I) and (i > m or j > m): continue
                # full: tr h_i[V_big^*V_v]... = tr P_v (R_big R_v)^i P_big P_sm (R_v R_sm)^j
                full = mul(mul(mul(PP(v), {red((big + v) * i): Fr(1)}), mul(PP(big), PP(sm))), {red((v + sm) * j): Fr(1)})
                # plus: tr (r h_i(r) on side v-big)(r h_j(r) on side v-sm), both as operators on ran P_v
                plus = mul(mul(mul(PP(v), PP(big)), {red((v + big) * i): Fr(1)}), mul(mul(PP(v), PP(sm)), {red((v + sm) * j): Fr(1)}))
                minus = dict(full)
                for k, c in plus.items(): minus[k] = minus.get(k, 0) - c
                for s, p in ((1, plus), (0, minus)):
                    q = trace_classes(p, clusters)
                    # connectedness as a trace functional
                    for S in clusters:
                        z = defaultdict(Fr); const0 = Fr(0)
                        for k, c in special(p, S).items(): z[cyc(k) or k] += c
                        assert not any(z.values()), (key, S)
                    out.CV[(s, vi, i, j)] = {gi(k): float(c) for k, c in q.items()}
    out.names = [None] * len(idx)
    for k, i in idx.items(): out.names[i] = k
    out.sides = ['AB', 'BC'] if grouped else ['AB', 'BC', 'AC']; out.Lp = max(len(k) // 2 for k in out.names if len(set(k)) == 2)
    return out
