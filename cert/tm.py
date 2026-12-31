"""Bivariate Taylor models on the box [-1,1]^2 (vectorised over many boxes) with rigorous error radii.
A TM is (C,e): f(xi,eta) in sum C[:,k] xi^i eta^j + [-e,e].  All float rounding is charged to e.
Elementary functions at centres use the decimal module (correctly rounded ln and sqrt)."""
import numpy as np
from decimal import Decimal, getcontext
from math import comb
import scipy.sparse as sps
getcontext().prec = 40
U = 2.0 ** -53
D = 7
MON = [(i, n - i) for n in range(D + 1) for i in range(n, -1, -1)]
IDX = {m: k for k, m in enumerate(MON)}
NT = len(MON)
_pa, _pb, _pc = [], [], []
for _a, (_i, _j) in enumerate(MON):
    for _b, (_k, _l) in enumerate(MON):
        if _i + _j + _k + _l <= D:
            _pa.append(_a); _pb.append(_b); _pc.append(IDX[(_i + _k, _j + _l)])
_pa = np.array(_pa); _pb = np.array(_pb)
_S = sps.csr_matrix((np.ones(len(_pc)), (_pc, np.arange(len(_pc)))), shape=(NT, len(_pc)))
UP = 1 + 2.0 ** -40      # generous multiplicative safety for radii (radii themselves are computed in floats)


class TM:
    __slots__ = ("C", "e")

    def __init__(s, C, e):
        s.C = C; s.e = e

    def l1(s):
        return np.abs(s.C).sum(1) * UP

    def __add__(s, o):
        if not isinstance(o, TM):
            C = s.C.copy(); C[:, 0] = C[:, 0] + o
            return TM(C, (s.e + 2 * U * (np.abs(s.C[:, 0]) + np.abs(o))) * UP)
        C = s.C + o.C
        return TM(C, (s.e + o.e + 2 * U * (s.l1() + o.l1())) * UP)
    __radd__ = __add__

    def __neg__(s):
        return TM(-s.C, s.e)

    def __sub__(s, o):
        return s + (-o)

    def __rsub__(s, o):
        return (-s) + o

    def __mul__(s, o):
        if not isinstance(o, TM):
            o_ = np.asarray(o, float); f = o_[:, None] if o_.ndim else o_
            return TM(s.C * f, (s.e * np.abs(o_) + 2 * U * s.l1() * np.abs(o_)) * UP)
        P = s.C[:, _pa] * o.C[:, _pb]
        C = (_S @ P.T).T
        kept = np.abs(P).sum(1); a = s.l1(); b = o.l1(); M = a * b
        over = np.maximum(M * UP - kept * (1 - 2.0 ** -40), 0) 
        return TM(C, (over + 80 * U * M + a * o.e + b * s.e + s.e * o.e) * UP)
    __rmul__ = __mul__

    def rng(s):
        r = (np.abs(s.C[:, 1:]).sum(1) + s.e) * UP
        return s.C[:, 0], r

    def bound(s):
        return (s.l1() + s.e) * UP

    def compose(s, series, rem):
        """series: (nb,K+1) coefficients of f(c0+h); rem bounds the remainder on |h|<=r; series rounding must be inside rem"""
        h = TM(s.C.copy(), s.e); h.C[:, 0] = 0
        K = series.shape[1] - 1
        out = const(series[:, K])
        for k in range(K - 1, -1, -1):
            out = out * h + series[:, k]
        return TM(out.C, (out.e + rem) * UP)

    def inv(s):
        c, r = s.rng(); assert np.all(np.abs(c) > r * 1.0001)
        x = r / np.abs(c) * UP
        ser = np.stack([(-1) ** k * c ** (-(k + 1.0)) for k in range(D + 1)], 1)
        rem = x ** (D + 1) / (np.abs(c) * (1 - x)) + 60 * U / np.abs(c) / (1 - x)
        return s.compose(ser, rem * UP)

    def log(s):
        c, r = s.rng(); assert np.all(c > r * 1.0001)
        x = r / c * UP
        l0 = np.array([float(Decimal(float(v)).ln()) for v in c])
        ser = np.stack([l0] + [(-1) ** (k + 1) / k * c ** (-float(k)) for k in range(1, D + 1)], 1)
        rem = x ** (D + 1) / ((D + 1) * (1 - x)) + 60 * U * (np.abs(l0) + x / (1 - x)) + 1e-300
        return s.compose(ser, rem * UP)

    def powhalf(s, sign):
        """s**(sign/2), sign=+-1"""
        c, r = s.rng(); assert np.all(c > r * 1.0001)
        x = r / c * UP; al = sign * 0.5
        q0 = np.array([float(Decimal(float(v)).sqrt()) for v in c]); q0 = q0 if sign > 0 else 1 / q0
        b = [1.0]
        for k in range(1, D + 2): b.append(b[-1] * (al - k + 1) / k)
        ser = np.stack([q0 * b[k] * c ** (-float(k)) for k in range(D + 1)], 1)
        # |binom(al,k)| <= 1 is decreasing in k for al=+-1/2
        rem = abs(b[D + 1]) * q0 * x ** (D + 1) / (1 - x) + 80 * U * q0 / (1 - x)
        return s.compose(ser, rem * UP)

    def integral(s):
        """(value, radius) of the integral over [-1,1]^2"""
        w = np.array([0 if (i % 2 or j % 2) else 4.0 / ((i + 1) * (j + 1)) for i, j in MON])
        v = s.C @ w
        return v, (4 * s.e + 80 * U * 4 * s.l1()) * UP


def const(v):
    v = np.asarray(v, float); C = np.zeros((len(v), NT)); C[:, 0] = v
    return TM(C, np.zeros(len(v)))


def var(c, h, axis):
    """c + h*xi (axis 0) or c+h*eta (axis 1); c,h floats taken as exact"""
    c = np.asarray(c, float); C = np.zeros((len(c), NT)); C[:, 0] = c; C[:, IDX[(1, 0) if axis == 0 else (0, 1)]] = h
    return TM(C, np.zeros(len(c)))


def bernstein(x, d):
    """list of TMs B_{i,d}(x) for a TM x"""
    y = 1 - x; px = [None] * (d + 1); py = [None] * (d + 1); n = len(x.e)
    px[0] = const(np.ones(n)); py[0] = const(np.ones(n))
    for i in range(1, d + 1): px[i] = px[i - 1] * x; py[i] = py[i - 1] * y
    return [px[i] * py[d - i] * float(comb(d, i)) for i in range(d + 1)]


def legendre(c, L):
    P = [const(np.ones(len(c.e))), c]
    for l in range(1, L): P.append((c * P[l] * (2.0 * l + 1) - P[l - 1] * float(l)) * (1.0 / (l + 1)))
    # 1/(l+1) is rounded: relative error U charged below
    for l in range(2, L + 1): P[l] = TM(P[l].C, (P[l].e + 4 * U * l * P[l].l1() + 40 * U) * UP)
    return P[: L + 1]


def spline_kernel(t, kap, delta):
    """k(t)=sum_a kap[a] B3(t/delta-a)/delta  (a=0..A), t a TM of nonnegative-or-any range; kap floats exact, delta float exact.
    returns TM"""
    A = len(kap) - 1; x = t * (1.0 / delta) 
    x = TM(x.C, (x.e + 2 * U * x.l1()) * UP)
    c, r = x.rng(); n = np.floor(c)
    # coefficients of the spline on [n,n+1] in powers of (x-n):  uses kap at n-1,n,n+1,n+2
    K = np.zeros(A + 12); K[4:4 + A + 1] = kap      # index a+4
    def g(a):
        a = a.astype(int); return np.where((a >= -4) & (a <= A + 6), K[np.clip(a + 4, 0, A + 11)], 0.0)
    k0, k1, k2, k3 = g(n - 1), g(n), g(n + 1), g(n + 2)
    c0 = (k0 + 4 * k1 + k2) / 6; c1 = (k2 - k0) / 2; c2 = (k0 - 2 * k1 + k2) / 2; c3 = (k3 - 3 * k2 + 3 * k1 - k0) / 6
    mag = np.abs(k0) + np.abs(k1) + np.abs(k2) + np.abs(k3)
    y = x - n
    v = ((y * c3 + c2) * y + c1) * y + c0
    # knots inside the range: jump of the cubic coefficient times distance^3
    extra = np.zeros(len(c)); lo = c - r; hi = c + r
    def c3f(m): return (g(m + 2) - 3 * g(m + 1) + 3 * g(m) - g(m - 1)) / 6
    span = int(np.ceil(r.max())) + 1; assert span < 60
    for j in range(1, span + 1):
        kn = n + j; ins = kn < hi; extra += np.where(ins, np.abs(c3f(n + j) - c3f(n + j - 1)) * np.maximum(hi - kn, 0) ** 3, 0)
        kn = n - j + 1; ins = kn > lo; extra += np.where(ins, np.abs(c3f(n - j + 1) - c3f(n - j)) * np.maximum(kn - lo, 0) ** 3, 0)
    v = v * (1.0 / delta)
    return TM(v.C, (v.e + 4 * U * v.l1() + (extra * (1 + 1e-9) + 60 * U * mag * (1 + r) ** 3) / delta) * UP)
