"""Second verifier of the exchange constant, written from the paper.  It imports nothing from cert/.
Input: certificate (npz), Gram bases as data (json).  Differences to verify_x3.py:
 - words: own reduction, and every table is tested against projections over the field with 2^31-1 elements;
 - positivity: a posteriori residual bound for X - delta - G G^T instead of the backward error theorem;
 - sup |f - f~|: Chebyshev interpolation with n nodes per variable on sub-boxes and the bound of f on complex polyellipses;
 - integrals of Bernstein polynomials: closed forms in rational arithmetic (one logarithm);
 - minimum over r: Fejer sums on a grid with a bound for the second derivative.
usage: second_verifier.py cert.npz bases.json [nsub] [nodes]"""
import sys, json, time
import numpy as np
from fractions import Fraction as Fr
from decimal import Decimal, getcontext
from math import comb, isqrt
from collections import defaultdict
import scipy.sparse as sp
getcontext().prec = 70
u = 2.0 ** -53; UP = 1 + 1e-13

# ------------------------------------------------------------------ discs: centre + radius, real or complex
class Disc:
    __slots__ = ('c', 'r')
    def __init__(s, c, r=None): s.c = np.asarray(c); s.r = np.zeros(s.c.shape) if r is None else np.broadcast_to(np.asarray(r, float), s.c.shape)
    def __add__(a, b):
        b = b if isinstance(b, Disc) else Disc(np.full(a.c.shape, float(b))); c = a.c + b.c; return Disc(c, (a.r + b.r + 2 * u * np.abs(c)) * UP)
    __radd__ = __add__
    def __neg__(a): return Disc(-a.c, a.r)
    def __sub__(a, b): return a + (-b if isinstance(b, Disc) else -float(b))
    def __rsub__(a, b): return (-a) + b
    def __mul__(a, b):
        if not isinstance(b, Disc): b = Disc(np.full(a.c.shape, float(b)))
        c = a.c * b.c; return Disc(c, (np.abs(a.c) * b.r + a.r * np.abs(b.c) + a.r * b.r + 6 * u * np.abs(a.c) * np.abs(b.c)) * UP + 1e-300)
    __rmul__ = __mul__
    def inv(a):
        m = np.abs(a.c) * (1 - 1e-14); assert np.all(m > a.r), 'disc contains 0'
        c = 1 / a.c; return Disc(c, (a.r / (m * (m - a.r)) + 8 * u * np.abs(c)) * UP)
    def sqrt(a):
        x = a.c.real; assert np.all(x > a.r * UP), 'branch cut'
        c = np.sqrt(a.c); return Disc(c, (a.r / (c.real + np.sqrt(x - a.r)) * (1 + 1e-12) + 16 * u * np.abs(c)) * UP)
    def abs(a): return (np.abs(a.c) + a.r) * UP
def frac_float(x):          # float and error bound of a rational number
    f = float(x); return f, 2 * u * abs(f) + 1e-300

# ------------------------------------------------------------------ words
def reduce_word(w):
    st = []
    for c in w:
        if st and st[-1] == c: st.pop()
        else: st.append(c)
    return ''.join(st)
_cl = {}
def cclass(w):              # representative up to rotation, reversal, cancellation; '' for words of length <= 1 after cancellation
    if w in _cl: return _cl[w]
    v = reduce_word(w)
    while len(v) > 1 and v[0] == v[-1]: v = reduce_word(v[1:] + v[0])
    if len(v) < 2: r = ''
    else:
        d = v + v; e = d[::-1]; n = len(v); r = min(min(d[i:i + n], e[i:i + n]) for i in range(n))
    _cl[w] = r; return r
def pmul(*ps):
    o = {'': Fr(1)}
    for p in ps:
        n = defaultdict(Fr)
        for a, x in o.items():
            for b, y in p.items(): n[reduce_word(a + b)] += x * y
        o = {k: v for k, v in n.items() if v}
    return o
def proj(a, s=1): return {'': Fr(1, 2), a: Fr(-s, 2)}
def star(p): return {k[::-1]: v for k, v in p.items()}
def psub(p, q):
    o = defaultdict(Fr, p)
    for k, v in q.items(): o[k] -= v
    return {k: v for k, v in o.items() if v}
def restrict(p, S):
    o = defaultdict(Fr)
    for k, v in p.items(): o[reduce_word([c for c in k if c in S])] += v
    return {k: v for k, v in o.items() if v}
def table(p, G):            # Re Tr p = sum 4 c_w N(w); returns {w: 4 c_w}
    o = defaultdict(Fr)
    for k, v in p.items():
        c = cclass(k)
        if c and not any(set(c) <= set(S) for S in G): o[c] += 4 * v
    return {k: v for k, v in o.items() if v}
VERT = [('A', 'B', 'C'), ('B', 'A', 'C'), ('C', 'B', 'A')]      # vertex, other end of the longer side, of the shorter side

MP = 2 ** 31 - 1
def mp(x): return x.numerator % MP * pow(x.denominator, -1, MP) % MP
class FieldModel:           # three symmetric idempotents over F_p
    def __init__(s, seed, n=6, ranks=(2, 3, 2)):
        rng = np.random.default_rng(seed); s.n = n; s.R = {}; s.P = {}
        for a, k in zip('ABC', ranks):
            while True:
                V = [[int(x) for x in row] for row in rng.integers(0, MP, (n, k))]; g = [[sum(V[t][i] * V[t][j] for t in range(n)) % MP for j in range(k)] for i in range(k)]; gi = s.inv(g)
                if gi is not None: break
            P = [[sum(V[i][x] * gi[x][y] * V[j][y] for x in range(k) for y in range(k)) % MP for j in range(n)] for i in range(n)]
            s.P[a] = np.array(P, dtype=object); s.R[a] = (np.array([[int(i == j) for j in range(n)] for i in range(n)], dtype=object) - 2 * s.P[a]) % MP
            assert ((s.P[a].dot(s.P[a]) - s.P[a]) % MP == 0).all() and (s.P[a] == s.P[a].T).all()
        s.M = {'': np.array([[int(i == j) for j in range(n)] for i in range(n)], dtype=object)}; s.t = {}
    @staticmethod
    def inv(g):
        k = len(g); M = [list(r) + [int(i == j) for j in range(k)] for i, r in enumerate(g)]
        for i in range(k):
            pv = next((r for r in range(i, k) if M[r][i] % MP), None)
            if pv is None: return None
            M[i], M[pv] = M[pv], M[i]; q = pow(M[i][i], -1, MP); M[i] = [x * q % MP for x in M[i]]
            for r in range(k):
                if r != i: f = M[r][i]; M[r] = [(x - f * y) % MP for x, y in zip(M[r], M[i])]
        return [r[k:] for r in M]
    def mat(s, w):
        if w not in s.M: s.M[w] = s.mat(w[:-1]).dot(s.R[w[-1]]) % MP
        return s.M[w]
    def poly(s, p): 
        o = np.zeros((s.n, s.n), dtype=object)
        for w, c in p.items(): o = (o + mp(c) * s.mat(w)) % MP
        return o
    def tr(s, w):
        if w not in s.t: s.t[w] = int(np.trace(s.mat(w))) % MP
        return s.t[w]
    def N4(s, w, G): return (s.tr(w) - s.n - sum(s.tr(reduce_word([c for c in w if c in S])) - s.n for S in G)) % MP
    def value(s, tab, G): return sum(mp(c / 4) * s.N4(w, G) for w, c in tab.items()) % MP

def word_tables(m, I, grouped, blocks):
    G = ['AC', 'B'] if grouped else ['A', 'B', 'C']; idx = {}; gi = lambda w: idx.setdefault(w, len(idx)); models = [FieldModel(1), FieldModel(2, 7, (3, 2, 3))]
    grams = []; ntest = 0
    for a, s, b, t, B in blocks:
        U = [{w: Fr(*c) for w, c in x.items()} for x in B]; left = [pmul(proj(a, s), x, proj(b, t)) for x in U]
        for y in left:
            for S in [''] + G: assert not restrict(y, S), 'basis element is not connected'
        n = len(U); rows = []; cols = []; vals = []
        Lm = [[f.poly(y) for y in left] for f in models]; Um = [[f.poly(x) for x in U] for f in models]
        for i in range(n):
            for j in range(i + 1):
                T = table(pmul(left[i], star(U[j])), G)
                for k, f in enumerate(models): assert int((Lm[k][i] * Um[k][j]).sum()) % MP == f.value(T, G), 'table'; ntest += 1      # Tr X Y^T
                for w, c in T.items():
                    fc = float(c); assert Fr(fc) == c; g = gi(w)
                    for ii, jj in {(i, j), (j, i)}: rows.append(ii * n + jj); cols.append(g); vals.append(fc)
        grams.append((n, rows, cols, vals))
    W = {}
    for v, (V, big, sm) in enumerate(VERT):
        for i in range(I):
            for j in range(I):
                # Y_i^s(k) = D_v^s P_big (R_v R_big)^i P_v ;  W^s_ij = Re Tr Y_i^s(k)^* Y_j^s(l)
                yb = pmul(proj(big), {(V + big) * i: Fr(1)}, proj(V)); ys = pmul(proj(sm), {(V + sm) * j: Fr(1)}, proj(V))
                for s in (1, 0):
                    p = pmul(star(yb), proj(V, 1 if s else -1), ys); T = table(p, G)
                    for f in models:
                        A = f.poly(pmul(proj(V, 1 if s else -1), yb)); C = f.poly(pmul(proj(V, 1 if s else -1), ys))
                        assert int((A * C).sum()) % MP == f.value(T, G), 'W table'; ntest += 1
                    W[s, v, i, j] = {gi(w): float(c) for w, c in T.items()}; assert all(Fr(float(c)) == c for c in T.values())
    names = sorted(idx, key=idx.get); nW = len(names)
    return names, [(n, sp.csr_matrix((x, (r, c)), shape=(n * n, nW))) for n, r, c, x in grams], W, ntest

# ------------------------------------------------------------------ positivity
def psd(X, what):
    assert np.array_equal(X, np.swapaxes(X, -1, -2)), what; X = X.reshape(-1, X.shape[-1], X.shape[-1]); n = X.shape[-1]
    for k in range(0, len(X), 200):
        Y = X[k:k + 200]; tr = np.trace(Y, axis1=1, axis2=2); d = 3e-13 * tr; assert np.all(tr >= 0), what
        G = np.linalg.cholesky(Y - d[:, None, None] * np.eye(n) + 1e-290 * np.eye(n)); H = G @ np.swapaxes(G, 1, 2)
        R = Y - H; R[:, range(n), range(n)] -= d[:, None]        # X = G G^T + d + R', |R'| <= |R| + rounding
        ag = np.abs(G); e = (n + 4) * u * (ag @ np.swapaxes(ag, 1, 2)) + 4 * u * (np.abs(Y) + np.abs(H)) + 4 * u * d[:, None, None]
        assert np.all(np.sqrt(((np.abs(R) + e) ** 2).sum((1, 2))) * 1.001 <= d + 1e-280), what

# ------------------------------------------------------------------ kernels, exact
def sqrt_frac(x):           # rational approximation of sqrt(x), relative error < 1e-40
    k = 10 ** 50; return Fr(isqrt(int(x * k * k)), k)
def exact(M): return [[Fr(float(x)) for x in r] for r in M]
def kernel(X, X0, I, als, Li):
    """coefficients of 1, e^{-alpha_b t}, for t>0, first index on the longer side"""
    n = len(als); X = exact(X); Li = exact(Li); K = [[[Fr(float(x)) for x in r] for r in X0]]
    XR = [[[[sum(X[a * I + i][(c + 1) * I + j] * Li[c][b] for c in range(n)) for b in range(n)] for j in range(I)] for i in range(I)] for a in range(n + 1)]      # X (1+Li)
    for b in range(n):
        M = [[Fr(0)] * I for _ in range(I)]; sb = sqrt_frac(2 * als[b])
        for i in range(I):
            for j in range(I):
                x = sb * XR[0][i][j][b]
                for a in range(n):
                    x += sqrt_frac(4 * als[a] * als[b]) / (als[a] + als[b]) * sum(Li[c][a] * XR[c + 1][i][j][b] for c in range(n))
                M[i][j] = x
        K.append(M)
    return K
def kdiff(K, L): return [[[x - y for x, y in zip(p, q)] for p, q in zip(k, l)] for k, l in zip(K, L)]

# ------------------------------------------------------------------ the functions f as (points x basis functions) @ (coefficients)
def shape(kind, r, y):
    if kind == 'L': q = 1 - r; return dict(pw=[r, q, r * q.inv()], iq2=(q * q).inv())
    c = y * y - 1 if kind == 'O' else r * y * 0.5
    D = 1 + r * r - 2 * (r * c); q = D.sqrt().inv(); return dict(c=c, q=q, D=D, cA=q * (r - c), cB=q * (1 - r * c), pw=[r * q, q, r], iq2=D)
def basis_functions(kind, r, y, dim, L, als, rho2, om):
    """per vertex: list of discs; order: Theta-term, then for each sequence (T_0..T_L, tails) the powers 1, e^{-alpha t}"""
    g = shape(kind, r, y); out = []; one = Disc(np.ones(r.c.shape, dtype=r.c.dtype))
    pwr = []
    for v in range(3):
        p = [one]; 
        while len(p) <= max(als): p.append(p[-1] * g['pw'][v])
        pwr.append([one] + [p[a] for a in als])
    if kind == 'L': return g, pwr
    c, q, cA, cB = g['c'], g['q'], g['cA'], g['cB']; q2 = q * q; q3 = q2 * q; q4 = q2 * q2; cos = [cA, cB, c]
    s2 = 2 - y * y if kind == 'O' else 1 - c * c           # sin^2 C = (y^2) s2 for kind O, s2 for kind A
    if dim == 3:
        jac = 2 * y if kind == 'O' else r * 0.5; m = [q4 * jac, r * r * q4 * jac, q2 * jac]
        h = 2 * one if kind == 'O' else r * 0.5                 # jac / (sin C / sqrt s2)
        A = [h * q3 * ((1 + cA) * (2 * s2).inv()).sqrt(), h * r * q3 * ((1 + cB) * (2 * s2).inv()).sqrt()]      # m (2-2cos)^(-1/2)
        minus = A + [q2 * jac * (2 - 2 * c).sqrt().inv()]
        plus = [m[0] * (2 + 2 * cA).sqrt().inv(), m[1] * (2 + 2 * cB).sqrt().inv(), 2 * q2 * (2 * one).sqrt().inv() if kind == 'O' else q2 * jac * (2 + 2 * c).sqrt().inv()]
    else:
        dg = 2 * s2.sqrt().inv() if kind == 'O' else r * 0.5 * s2.sqrt().inv(); tp = Disc(np.full(r.c.shape, 0.6366197723675814), 1e-16) * dg; m = [tp * q3, tp * r * q3, tp * q2]
    for v in range(3):
        x = cos[v]; fs = []
        if dim == 3:
            P = [one, x]
            for l in range(2, L + 1): P.append(((2 * l - 1) * (x * P[-1]) - (l - 1) * P[-2]) * Disc(np.full(r.c.shape, 1 / l), u))
            seq = [m[v] * P[l] * (2 * l + 1) for l in range(L + 1)]
            S1 = one * 0.; S2 = one * 0.
            for l in range(L + 1): S1 = S1 + P[l]; S2 = S2 + P[l] * (-1) ** l
            a = minus[v] - m[v] * S1; b = plus[v] - m[v] * S2
            for e in (0, 1): le = L + 1 if (L + 1) % 2 == e else L + 2; seq.append((a + b * (-1) ** e) * ((2 * le + 1) / 2))
        else:
            C = [one, x]
            while len(C) <= L + 2: C.append(2 * (x * C[-1]) - C[-2])
            seq = [m[v] * C[l] * (2 if l else 1) for l in range(L + 1)]
            for h_ in range(len(rho2)):
                z = float(rho2[h_]); den = (1 + Disc(np.full(r.c.shape, z)) * z - (2 * z) * C[2]).inv()
                for e in (0, 1): le = L + 1 if (L + 1) % 2 == e else L + 2; seq.append(m[v] * (C[le] - C[le - 2] * z) * den * (2 * om))
        fs = [m[v] * x] + [s * p for s in seq for p in pwr[v]]; out.append(fs)
    return g, out

def main(path, basefile, nsub=8, nn=22, ell=4.0):
    t0 = time.time(); say = lambda *a: print('%5.0fs' % (time.time() - t0), *a, flush=True)
    Z0 = np.load(path); Z = {k: Z0[k] for k in Z0.files}; m, I, Lw, L = [int(v) for v in Z['ints']]; als = [int(a) for a in Z['als']]; assert als == list(Z['als']) and min(als) >= 1 and len(set(als)) == len(als)
    dim = int(Z['dim']) if 'dim' in Z else 3; rho = [float(x) for x in Z['rho']] if dim == 2 else []; nh = len(rho); rho2 = [x * x for x in rho]; om = 1 / nh if nh else 0; assert all(0 <= x < 1 for x in rho2) and nh * Fr(om) <= 1
    # global matrices
    for k in Z:
        if k.startswith('G_'): psd(Z[k], k)
    G0 = Z['G_cost']; assert G0[0, 0] == 1 and G0.shape == (m + 2, m + 2); g = -G0[0, 1:]; Th = np.zeros((I, I)); Th[:m + 1, :m + 1] = G0[1:, 1:]
    ntail = 2 if dim == 3 else 2 * nh; names = [('T', l) for l in range(L + 1)] + [('tail', z) for z in range(ntail)] + [('rest', 0), ('rest', 1)]
    par = [l % 2 for l in range(L + 1)] + [z % 2 for z in range(ntail)]; Kd = {}; Kr = {}; beta = {}
    for s in (0, 1):
        K = {nm: kernel(Z['G_%s_%d_%d' % (nm[0], s, nm[1])], Z['G_c%s_%d_%d' % (nm[0], s, nm[1])], I, als, Z['Li']) for nm in names}
        Kr[s] = [K['rest', 0], K['rest', 1]]; Kd[s] = [kdiff(K[nm], K['rest', e]) for nm, e in zip(names, par)]
        top = [Z['G_%s_%d_%d' % (nm[0], s, nm[1])][:I, :I] for nm in names]; b = sum(top) / len(top); b = (b + b.T) / 2; b = b + np.eye(I) * (1.02 * max(np.linalg.norm(x - b, 2) for x in top) + 1e-9 * np.trace(b)); beta[s] = b
        for x in top: d = b - x; e = 2 * u * np.abs(d).sum(); psd((d + d.T) / 2 - 2 * e * np.eye(I), 'beta')
    say('matrices positive, kernels expanded in rational arithmetic')
    # coefficient matrix (basis functions x (s,i,j)) with error bounds
    keys = [(s, i, j) for s in (0, 1) for i in range(I) for j in range(I)]; cs = 1 + len(par) * (len(als) + 1); CO = np.zeros((cs, len(keys))); CE = np.zeros_like(CO)
    for k, (s, i, j) in enumerate(keys):
        CO[0, k] = dim * Th[i, j]; CE[0, k] = 2 * u * abs(CO[0, k]); x = 1
        for D_ in Kd[s]:
            for a in range(len(als) + 1): CO[x, k], CE[x, k] = frac_float(D_[a][i][j]); x += 1
    CL = np.zeros((2, len(als) + 1, len(keys))); LE = np.zeros_like(CL)          # collinear shapes: sum (A,B) and difference (C) of the two rest kernels
    for k, (s, i, j) in enumerate(keys):
        for a in range(len(als) + 1):
            for z, sg in ((0, 1), (1, -1)): CL[z, a, k], LE[z, a, k] = frac_float(Kr[s][0][a][i][j] + sg * Kr[s][1][a][i][j])
    # tiling
    cover = {'O': [], 'A': [], 'L': []}
    for P in range(int(Z['npatch'])):
        k = str(Z['kind_%d' % P]); x = Z['xs_%d' % P]; assert np.all(np.diff(x) > 0); cover[k].append((x[0], x[-1])); assert bool(Z['grouped_%d' % P]) or x[0] > 0
        if k != 'L': y = Z['ys_%d' % P]; assert y[0] == 0 and y[-1] == 1 and np.all(np.diff(y) > 0)
    for k, w in cover.items():
        w.sort(); assert w[0][0] == 0 and w[-1][1] == (.5 if k == 'L' else 1) and all(a[1] == b[0] for a, b in zip(w, w[1:]))
    BD = json.load(open(basefile)); WT = {}; PM = defaultdict(float); err_pair = err_fit = err_word = 0.
    ref = lambda d: (1 - np.cos((np.arange(d + 1) + .5) * np.pi / (d + 1))) / 2      # reference points of the fit (any choice is admissible)
    bern = lambda d, z: np.array([[comb(d, i) * t ** i * (1 - t) ** (d - i) for i in range(d + 1)] for t in z])
    th = (np.arange(nn) + .5) * np.pi / nn; cn = np.cos(th); TT = np.cos(np.outer(np.arange(nn), th)) * 2 / nn; TT[0] /= 2; Leb = 1 + 2 / np.pi * np.log(nn) + 1e-6
    ax = (ell + 1 / ell) / 2 * (1 + 1e-12)
    def cell_cost(nsub, a, b, c, d, two, evaluate, F3, dx, dy):       # sum over vertices and (s,i,j) of  sup |f - f~| x bound of the integral of |W|
        hx = (b - a) / 2 / nsub; mx = a + hx * (2 * np.arange(nsub) + 1); ny = nsub if two else 1; hy = (d - c) / 2 / ny; my = c + hy * (2 * np.arange(ny) + 1); cost = 0.
        AX, AY = [w.ravel() for w in np.meshgrid(mx, my, indexing='ij')]; n2 = nn if two else 1; cy = cn if two else np.zeros(1); sl = 1e-15 * (abs(a) + abs(b) + abs(c) + abs(d) + 1)       # sl: rounding of centres and nodes
        def bd(D_, lo, hi, dg):
            iw = Disc(np.array([hi - lo]), np.array([2 * u * abs(hi - lo)])).inv(); t = (D_ - lo) * iw; t1 = (float(hi) - D_) * iw; p = [Disc(np.ones(len(D_.c)))]; q = [Disc(np.ones(len(D_.c)))]
            for _ in range(dg): p.append(p[-1] * t); q.append(q[-1] * t1)
            return [p[n] * q[dg - n] * comb(dg, n) for n in range(dg + 1)]
        # (1) bound on the polyellipses (contained in products of discs), for all boxes first
        batches = [(AX[z:z + 64], AY[z:z + 64]) for z in range(0, len(AX), 64)]
        bigs = [evaluate(Disc(MX.astype(complex), np.full(len(MX), hx * ax + sl)), Disc(MY.astype(complex), np.full(len(MX), hy * ax + sl)) if two else None) for MX, MY in batches]
        for (MX, MY), (gg, big) in zip(batches, bigs):
            nbx = len(MX); q2sup = np.minimum(gg['iq2'].abs(), 4.0); area = (4 * hx * hy if two else 2 * hx) * UP; Aq = area * q2sup
            # (2) values at the Chebyshev nodes
            X = (MX[:, None, None] + hx * cn[None, :, None] + np.zeros((1, 1, n2))).ravel(); Y = (MY[:, None, None] + hy * cy[None, None, :] + np.zeros((1, nn, 1))).ravel()
            XD = Disc(X, np.full(len(X), sl)); YD = Disc(Y, np.full(len(Y), sl)) if two else None; _, val = evaluate(XD, YD)
            BX = bd(XD, a, b, dx); BY = bd(YD, c, d, dy) if two else [Disc(np.ones(len(X)))]; BB = [p * q for p in BX for q in BY]; Bc = np.stack([z.c for z in BB], -1); Br = np.stack([z.r for z in BB], -1)
            for v in range(3):
                F = F3[v]; aF = np.abs(F); e = val[v][0] - Bc @ F; rad = val[v][1] + Br @ aF + 2 * (len(F) + 4) * u * (np.abs(Bc) @ aF) + 2 * u * np.abs(val[v][0])
                e = e.reshape(nbx, nn, n2, -1); rad = rad.reshape(nbx, nn * n2, -1).max(1)
                co = np.einsum('ka,bacz->bkcz', TT, e)
                if two: co = np.einsum('lc,bkcz->bklz', TT, co)
                sup = np.abs(co).sum((1, 2)) * (1 + 1e-10) + 1e-13 * nn * nn * np.abs(e).max((1, 2)) + Leb ** 2 * rad * 1.0001
                M = np.abs(big[v][0]) + big[v][1]; sup += 16 * M * ell ** -nn / (1 - 1 / ell) ** 2 * (1 + 1e-9)       # aliasing and truncation
                for z, (s, i_, j_) in enumerate(keys):
                    hi, hj = 2 * i_ + 1, 2 * j_ + 1
                    Wp = [hi * area + 0 * Aq, np.minimum(hi * area, hj * Aq), hi * Aq][v]; Wf = [hi, hi * hj, hi][v] * (area + Aq) / 2      # table of the paper: |W^+|, |W^+ + W^-|
                    cost += float(np.sum(sup[:, z] * (Wp if s else Wp + Wf))) * UP
        return cost
    for P in range(int(Z['npatch'])):
        kind = str(Z['kind_%d' % P]); gr = bool(Z['grouped_%d' % P]); xs = Z['xs_%d' % P]; two = kind != 'L'; ys = Z['ys_%d' % P] if two else np.array([0., 1.]); dx, dy = [int(v) for v in Z['deg_%d' % P]]
        if gr not in WT: WT[gr] = word_tables(m, I, gr, BD[str(gr)]); say('word tables', 'grouped' if gr else 'single', len(WT[gr][0]), 'words;', WT[gr][3], 'tests over F_p passed')
        wn, grams, W, _ = WT[gr]; nb = (dx + 1) * (dy + 1); cells = [(i, j) for i in range(len(xs) - 1) for j in range(len(ys) - 1)]; nc = len(cells)
        Tr = np.kron(np.linalg.inv(bern(dx, ref(dx))), np.linalg.inv(bern(dy, ref(dy))) if two else np.eye(1)); fit = np.zeros((3, nc, nb, len(keys)))
        def evaluate(r, y):     # list over vertices of (centre, radius) arrays (points x keys)
            gg, fs = basis_functions(kind, r, y, dim, L, als, rho2, om); o = []
            for v in range(3):
                Phi = np.stack([f.c for f in fs[v]], -1); PR = np.stack([f.r for f in fs[v]], -1); C, E = (CO, CE) if two else (CL[v // 2], LE[v // 2])
                a = np.abs(Phi); o.append((Phi @ C, ((PR @ np.abs(C)) + (a + PR) @ E + 2 * (len(C) + 4) * u * (a @ np.abs(C))) * (1 + 1e-12)))
            return gg, o
        for k, (i, j) in enumerate(cells):
            a, b = xs[i], xs[i + 1]; c, d = ys[j], ys[j + 1]; px = a + (b - a) * ref(dx); py = c + (d - c) * ref(dy) if two else np.array([0.])
            _, o = evaluate(Disc(np.repeat(px, len(py))), Disc(np.tile(py, len(px))) if two else None)
            for v in range(3): fit[v, k] = Tr @ o[v][0]
            for ns in (nsub, 2 * nsub, 4 * nsub, 8 * nsub):       # refine the cell until every disc avoids the singularities
                try: err_fit += cell_cost(ns, a, b, c, d, two, evaluate, fit[:, k], dx, dy); break
                except AssertionError:
                    if ns == 8 * nsub: raise
        say('patch', P, kind, 'cells', nc, 'cumulative fit cost %.3e' % err_fit)
        # integrals of the Bernstein polynomials against 1, q^-2, p^-2, exact up to 60 digits
        def lnf(x): return Fr((Decimal(x.numerator) / Decimal(x.denominator)).ln())
        def mom(lo, hi, dg, k, flip=False):   # int B_i(x) x^k dx, or x -> (1-x)^k with flip
            lo, hi = Fr(float(lo)), Fr(float(hi)); o = []
            for i_ in range(dg + 1):
                po = [Fr(1)]
                for f in [(-lo, Fr(1))] * i_ + [(hi, Fr(-1))] * (dg - i_):
                    if flip: f = (f[0] + f[1], -f[1])            # in the variable x' = 1-x
                    po = [(po[t] if t < len(po) else 0) * f[0] + (po[t - 1] * f[1] if t else 0) for t in range(len(po) + 1)]
                l_, h_ = (1 - hi, 1 - lo) if flip else (lo, hi); S = Fr(0)
                for t, c_ in enumerate(po):
                    e_ = t + k
                    if c_: S += c_ * (lnf(h_ / l_) if e_ == -1 else (h_ ** (e_ + 1) - l_ ** (e_ + 1)) / (e_ + 1))
                o.append(S * comb(dg, i_) / (hi - lo) ** dg)
            return o
        if kind == 'L': wt = {'AB': [(1, 0, 0)], 'BC': None, 'AC': [(1, -2, 0)]}
        elif kind == 'O': wt = {'AB': [(1, 0, 0)], 'BC': [(1, 0, 0), (2, 1, 0), (1, 2, 0), (-2, 1, 2)], 'AC': [(1, -2, 0), (2, -1, 0), (1, 0, 0), (-2, -1, 2)]}
        else: wt = {'AB': [(1, 0, 0)], 'BC': [(1, 0, 0), (1, 2, 0), (-1, 2, 1)], 'AC': [(1, -2, 0), (1, 0, 0), (-1, 0, 1)]}
        INT = {}
        for sd in ('AB', 'BC') if gr else ('AB', 'BC', 'AC'):
            V = np.zeros((nc, nb))
            for k, (i, j) in enumerate(cells):
                if wt[sd] is None: V[k] = [float(x) for x in mom(xs[i], xs[i + 1], dx, -2, True)]; continue
                tot = [Fr(0)] * nb
                for c_, kr, ky in wt[sd]:
                    mr = mom(xs[i], xs[i + 1], dx, kr); my_ = mom(ys[j], ys[j + 1], dy, ky) if two else [Fr(1)]
                    for a_ in range(dx + 1):
                        for b_ in range(dy + 1): tot[a_ * (dy + 1) + b_] += c_ * mr[a_] * my_[b_]
                V[k] = [float(x) for x in tot]
            assert np.all(V > 0); INT[sd] = V.ravel()
        # word identities
        tot = np.zeros((nc * nb, len(wn))); mag = np.zeros_like(tot); S = np.zeros((3 * len(keys), len(wn)))
        for v in range(3):
            for z, (s, i_, j_) in enumerate(keys):
                for w, x in W[s, v, i_, j_].items(): S[v * len(keys) + z, w] = x
        Fa = fit.transpose(1, 2, 0, 3).reshape(nc * nb, -1); tot += Fa @ S; mag += np.abs(Fa) @ np.abs(S)
        for b_, (n, Sb) in enumerate(grams):
            Lb = Z['L_%d_%d' % (P, b_)]; assert Lb.shape == (nc * nb, n, n); psd(Lb, 'L_%d_%d' % (P, b_)); Lb = Lb.reshape(nc * nb, n * n); tot += (Sb.T @ Lb.T).T; mag += (abs(Sb).T @ np.abs(Lb).T).T
        assert 'L_%d_%d' % (P, len(grams)) not in Z; rnd = 3000 * u * mag
        for w, name in enumerate(wn):
            al, be, ga = [name.count(c_) for c_ in 'ABC']; st = ''.join(sorted(set(name))); dev = np.abs(tot[:, w]) + rnd[:, w]
            if len(st) == 3:
                AB, BC = INT['AB'], INT['BC']; bd1 = be * (al + ga) * (al * AB + ga * BC)
                if not gr: AC = INT['AC']; bd1 = np.minimum(np.minimum(bd1 + min(al, ga) ** 2 * AC, ga * (al + be) * (al * AC + be * BC) + min(al, be) ** 2 * AB), al * (be + ga) * (be * AB + ga * AC) + min(be, ga) ** 2 * BC)
                err_word += float(np.sum(dev * bd1)) * UP
            else:
                l = len(name) // 2; V = INT[st]; PM[l] += float(np.sum(tot[:, w] * V)); err_pair += l * l * float(np.sum(rnd[:, w] * V) + (nc * nb + 8) * u * np.sum(np.abs(tot[:, w]) * V)) * UP
        say('patch', P, 'residual cost %.3e' % err_word)
    # sum_l H_l q_l(r)/r^2: H = -(PM + <beta,Delta>) + gain
    H = defaultdict(float)
    for l, x in PM.items(): H[l] -= x
    for i in range(m + 1): H[i] += g[i]; H[i + 1] += g[i]
    for s in (0, 1):
        for i in range(I):
            for j in range(I):
                # h_i h_j = (T_{2(i+j+1)} + T_{2|i-j|})/2, r^2 = (1+T_2)/2, in the variable T_{2l}
                hh = defaultdict(float); hh[i + j + 1] += .5; hh[abs(i - j)] += .5; rr = defaultdict(float)
                for l, x in hh.items(): rr[l] += x / 2; rr[l + 1] += x / 4; rr[abs(l - 1)] += x / 4
                if s == 0:
                    for l in list(rr): rr[l] = -rr[l]
                    for l, x in hh.items(): rr[l] += x
                assert abs(sum(x * (-1) ** l for l, x in rr.items())) < 1e-15
                for l, x in rr.items(): H[l] -= 2 * x * beta[s][i, j]      # sum x T_{2l} = 2 sum x q_l
    H.pop(0, None); lm = max(H); C = np.zeros(lm)          # q_l(r)/r^2 = (-1)^(l+1) [l + 2 sum_{k<l} (l-k) cos 2k psi], r = sin psi
    for l, x in H.items():
        C[0] += (-1) ** (l + 1) * l * x
        for k in range(1, l): C[k] += (-1) ** (l + 1) * 2 * (l - k) * x
    err_pair += 1e-12 * sum(l * l * abs(x) for l, x in H.items())
    ng = 60001; psi = np.linspace(0, np.pi / 2, ng); kk = np.arange(lm); mn = min(float((np.cos(2 * np.outer(psi[a:a + 5000], kk)) @ C).min()) for a in range(0, ng, 5000))
    corr = (np.pi / 2 / (ng - 1)) ** 2 / 8 * float((4 * kk ** 2 * np.abs(C)).sum()) * 1.001 + 1e-12 * np.abs(C).sum()
    kap = mn - corr - err_fit - err_word - err_pair
    say('minimum %.8f (grid correction %.1e); costs: fit %.3e, residuals %.3e, rounding %.3e' % (mn, corr, err_fit, err_word, err_pair))
    print('SECOND VERIFIER (d=%d): kappa >= %.8f, R_X <= %.8f' % (dim, np.floor(kap * 1e8) / 1e8, np.ceil(.5 / kap * 1e8) / 1e8)); return kap
if __name__ == '__main__': main(sys.argv[1], sys.argv[2], *[int(x) for x in sys.argv[3:5]])
