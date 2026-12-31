"""Independent re-verification (no python-flint) of the four finite ingredients of the second kinetic estimate
(Zhang #804 sections 5-9 with the data of Abdulsater pc2802: nash.json, cubic_3d.json, groups_3d.json), and the
final assembly with a given exchange constant R_X.
usage: verify_branch2.py DATA_DIR R_X_upper(as decimal string) B shape pivot target"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from collections import defaultdict
from math import comb, factorial
import numpy as np
from ivl import I, PI

# ---------- exact linear algebra
def is_pd_int(M):
    """fraction-free LDL (Bareiss) with exact integers: all leading minors positive"""
    n = len(M); A = [list(map(int, r)) for r in M]; prev = 1
    assert all(A[i][j] == A[j][i] for i in range(n) for j in range(n))
    for k in range(n):
        if A[k][k] <= 0: return False
        for i in range(k + 1, n):
            for j in range(k + 1, n): A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // prev
        prev = A[k][k]
    return True

# ---------- 1. cubic trace inequality
def check_cubic(path):
    d = json.load(open(path)); al, d0, c = Fr(d['alpha']), Fr(d['d0']), Fr(d['c2']); den = d['den']
    def orbit(s):
        w = list(s); ch = True
        while ch:
            ch = False; o = []
            for x in w:
                if x == 'p' and o and o[-1] == 'p': ch = True
                else: o.append(x)
            w = o
            if len(w) > 1 and w[0] == 'p' and w[-1] == 'p': w.pop(); ch = True
        s = ''.join(w); return min(u[i:] + u[:i] for u in (s, s[::-1]) for i in range(len(u)))
    T = defaultdict(Fr)
    # RHS - LHS of  Tr(A+Y)^3 <= S-(1-al)(S-Tr A^3)+3 Tr W^3Q + c Tr W Y^2,  Q=d0 q
    for word, x in (('wwwp', al), ('wpwpwp', -al), ('wwwq', 3 * d0), ('wpwpwq', -3 * d0), ('wpwqwq', -3 * d0**2), ('wqwqwq', -d0**3), ('wwqwq', c * d0**2)): T[orbit(word)] += x
    for b in d['blocks']:
        G = b['gram']; n = len(G); M = [[G[i][j] if j <= i else G[j][i] for j in range(n)] for i in range(n)]; assert is_pd_int(M)
        Bx = {'p': [(1, 'p')], 'q': [(1, 'q')], '1-p': [(1, ''), (-1, 'p')], '1-q': [(1, ''), (-1, 'q')]}[b['weight']]
        if b['weight'][0] == '1': assert all(u + v for r in b['basis'] for h, u, v in r)
        assert all(set(u + v) <= set('pq') for r in b['basis'] for h, u, v in r)
        for i in range(n):
            for j in range(n):
                for hi, ui, vi in b['basis'][i]:
                    for hj, uj, vj in b['basis'][j]:
                        for s, x in Bx: T[orbit('w' + vi[::-1] + 'w' + ui[::-1] + x + uj + 'w' + vj)] -= Fr(M[i][j] * hi * hj * s, den)
    bad = {k: v for k, v in T.items() if v}
    assert not bad, bad
    print('cubic inequality: alpha=%s d0=%s c=%s, %d orbits cancel exactly' % (al, d0, c, len(T))); return al, d0, c

# ---------- 2. scale distribution (groups) inequality
def check_groups(path):
    d = json.load(open(path)); k, J = Fr(d['k']), Fr(d['J']); den = d['den']; ell = Fr(d['ell'], den)
    x = [Fr(r[0], den) for r in d['steps']]; p = [Fr(r[1], den) for r in d['steps']]; h = [Fr(r[2], den) for r in d['steps']]
    assert all(a < b for a, b in zip([Fr(0)] + x, x)) and min(p) >= 0 and min(h) >= 0
    nm = sum(a * b for a, b in zip(x, p)); p = [v / nm for v in p]            # int p = 1
    cum = lambda q: [sum(q[i:]) for i in range(len(q))]
    P, H_ = cum(p), cum(h); dx = [b - a for a, b in zip([Fr(0)] + x, x)]
    A = sum(w * v**3 for w, v in zip(dx, P)); H = sum(w * v**3 for w, v in zip(dx, H_))
    F = lambda w: sum(a * b * min(xi, xj * w) for xi, a in zip(x, p) for xj, b in zip(x, h))      # F at z^3=w, concave in w
    c6 = ell - (A + k) / 3; c0 = -2 * H / 3 + k / 3
    assert c6 > 0 and 24 * c6 > 4 * ell and 2 * F(Fr(8)) + c0 - 16 * ell + 64 * c6 >= J
    cnt = 0; st = [(Fr(i, 40), Fr(i + 1, 40)) for i in range(80)]
    while st:
        a, b = st.pop(); wa, wb = a**3, b**3; Fa, Fb = F(wa), F(wb); s = (Fb - Fa) / (wb - wa)
        pol = [2 * (Fa - s * wa) + c0 - J, 0, 0, 2 * s, -ell, 0, c6]
        # Bernstein coefficients on [a,b]
        q = [sum(pol[m] * comb(m, i) * a**(m - i) * (b - a)**i for m in range(i, 7)) for i in range(7)]
        B = [sum(Fr(comb(i, m), comb(6, m)) * q[m] for m in range(i + 1)) for i in range(7)]
        if min(B) >= 0: cnt += 1
        else:
            assert b - a > Fr(1, 10**5); st += [(a, (a + b) / 2), ((a + b) / 2, b)]
    print('scale distribution: k=%s J=%s, %d exact panels' % (k, J, cnt)); return k, J

# ---------- 3. Fourier minorant for the matrix Nash inequality
FX = 1 << 110
def _sincos_fixed(num, den, pi_fx):
    """sin,cos of num/den as fixed point integers with error < 2^-95 (own Taylor evaluation)"""
    x = (num * FX) // den; q = (2 * x + pi_fx // 1) // (2 * (pi_fx // 2)) if False else round(Fr(2 * x, pi_fx)); r = x - q * pi_fx // 2
    s = t = r; k = 1; c = u = FX
    while abs(t) > 1 or abs(u) > 1:
        u = -(u * r // FX) * r // FX // ((2 * k - 1) * (2 * k)); c += u
        t = -(t * r // FX) * r // FX // ((2 * k) * (2 * k + 1)); s += t; k += 1
    q %= 4; return [(s, c), (c, -s), (-s, -c), (-c, s)][q]
def check_nash(path):
    d = json.load(open(path)); L = int(d['span']); sc = int(d['scale']); kap = Fr(str(d['kappa'])); at = [(int(a), int(b)) for a, b in d['atoms']]
    assert all(0 < t <= L * sc and w > 0 for t, w in at); W = Fr(sum(w for t, w in at), sc)
    cut = 1
    while cut**2 - Fr(2, cut) - W <= kap: cut += 1                  # |xi|>=cut: xi^2-2/|xi|-W > kappa, increasing
    # panels xi=c+h y, |y|<=1, h=1/(4L); Taylor degree K-1 with remainder (2L+W)(h L)^K/K!  (2 sin(L xi)/xi=int_{-L}^{L} cos)
    K = 14; h = Fr(1, 4 * L); n = 2 * L * cut; rem = float((2 * L + W) * (h * L)**K / factorial(K)) * (1 + 1e-9)
    pf = int((PI.lo + PI.hi) / 2 * FX) if False else int(Fr(PI.lo) * FX)
    t = np.array([a / sc for a, b in at]); w = np.array([b / sc for a, b in at]); fac = np.array([[w_ * (t_ * float(h))**j / factorial(j) for j in range(K)] for t_, w_ in zip(t, w)])
    allmin = np.inf; leaves = 0
    for i0 in range(0, n, 64):
        ii = list(range(i0, min(n, i0 + 64))); C = np.zeros((len(ii), K))
        for r, i in enumerate(ii):
            cn, cd = 2 * i + 1, 4 * L                                # centre c=cn/cd
            sv = np.empty(len(at)); cv = np.empty(len(at))
            for m, (a, b) in enumerate(at):
                s, c = _sincos_fixed(a * cn, sc * cd, pf); sv[m] = s / FX; cv[m] = c / FX
            for j in range(K):                                       # -w cos(t(c+hy)): derivatives cos,-sin,-cos,sin
                q = [cv, -sv, -cv, sv][j % 4]; C[r, j] -= q @ fac[:, j]
            s, c = _sincos_fixed(L * cn, cd, pf); s /= FX; c /= FX; ce = cn / cd; prev = 0.0
            for j in range(K):                                       # g(xi)=2 sin(L xi)/xi : xi g = 2 sin
                prev = (2 * [s, c, -s, -c][j % 4] * float((L * h)**j / factorial(j)) - float(h) * prev) / ce; C[r, j] += prev
            C[r, 0] += ce * ce; C[r, 1] += 2 * ce * float(h); C[r, 2] += float(h) ** 2
        # float error of the coefficients: |terms| <= (W+2L)*(few ulp) ; recursion for g has gain (h/c)^j <= 1 since c>=h
        err = 1e-12 * float(W + 2 * L + 4) + rem
        lo = np.full(len(ii), -1.0); hi = np.full(len(ii), 1.0); idx = np.arange(len(ii)); 
        while len(idx):
            m = (lo + hi) / 2; hw = (hi - lo) / 2; Q = C[idx]
            S = np.zeros_like(Q)                                      # shift polynomial to m, scale hw
            for j in range(K):
                S[:, j] = sum(Q[:, l] * comb(l, j) * m ** (l - j) for l in range(j, K)) * hw ** j
            # lower bound: min of quadratic part exactly + rest
            a0, a1, a2 = S[:, 0], S[:, 1], S[:, 2]; v = np.where((a2 > 0) & (np.abs(a1) < 2 * a2), a0 - a1**2 / (4 * np.where(a2 > 0, a2, 1)), a0 + np.minimum(a2, 0) * 1.0 - np.abs(a1) + np.where(a2 > 0, 0 * a2, 0))
            assert not np.any(S[:, 0] + err < float(kap)), 'Nash minorant below kappa at a midpoint'
            low = v - np.abs(S[:, 3:]).sum(1) - err; ok = low > float(kap) * (1 + 1e-15)
            if ok.any(): allmin = min(allmin, low[ok].min())
            leaves += int(ok.sum()); b = ~ok; assert np.all(hw[b] > 1e-7), 'Nash failed'
            idx = np.r_[idx[b], idx[b]]; lo, hi = np.r_[lo[b], m[b]], np.r_[m[b], hi[b]]
    print('Fourier minorant: L=%d, %d atoms, kappa=%s, %d leaves, smallest certified value - kappa = %.2e' % (L, len(at), kap, leaves, allmin - float(kap)))
    kc = Fr(6, 5) * (Fr(3, 2) * PI) ** Fr(2, 3); return (kc / I(kap)) ** Fr(3, 2)

# ---------- 4. tilt lemma integral
def check_tilt():
    """Lemma (rectangle): derivative tests and the integral (16 sqrt K/(5 pi)) int ... <= r_S = 1.00151987, x=u^84."""
    d, p, H0, w0, ze = Fr(1, 12), Fr(2, 21), Fr(179, 200), Fr(9, 8), Fr(91, 100)
    dy = d / 6; dz = Fr(17, 144) + d / 9; ky = dy**2 + p**2 / 4; kz = dz**2 + p**2 / 4 + 8 * (dz - d / 8)**2
    Z = I(ze); assert H0 * w0**2 * Z ** (-2 * (12 * dy + Fr(3, 2))) < 4 * H0 - 2
    # (tilttest) k_j >= d_j^2+P^2/4 + r/(1-r)(beta_j+d_j-P/2)^2 on inner, middle, outer ranges
    assert I(ky) >= I(dy**2 / (1 - ze)) and I(kz) >= dz**2 / (1 - Fr(8, 9) * Z ** Fr(1, 4))                      # outer: r=zeta, (8/9)zeta^(1/4)
    assert ky >= dy**2 and kz >= dz**2 + 8 * (dz - 3 * dy / 4 - Fr(1, 32))**2                                  # middle: P=0, beta=(-dy,-3dy/4-1/32)
    brk = [Fr(0), Fr(3, 500), Fr(97, 250), Fr(1)]; Ps = [d, p, -p]
    for P in Ps:
        q = P - d; by = P / 3 + q / 6; bz = 3 * P / 8 + q / 8; assert by + dy == P / 2 and P + 2 * q < Fr(1, 2)
        assert ky >= dy**2 + P**2 / 4 and kz >= dz**2 + P**2 / 4 + 8 * (bz + dz - P / 2)**2
    # H=a x^-P, w=b x^-q continuous, H(1)=H0,w(1)=w0;  L(x)=1/2 int_0^x (3-w^2)H s^-1/2 ds
    pc = []; Hh, wh = I(H0), I(w0)
    for i in (2, 1, 0):
        P = Ps[i]; q = P - d; x1 = I(brk[i + 1]); a = Hh * x1 ** P if i < 2 else Hh; b = wh * x1 ** q if i < 2 else wh
        if i > 0: x0 = I(brk[i]); Hh = a * x0 ** (-P); wh = b * x0 ** (-q)
        pc.append((i, P, q, a, b))
    pc.reverse(); Lc = I(0); cs = []
    prim = lambda x, P, q, a, b: 3 * a * x ** (Fr(1, 2) - P) / (1 - 2 * P) - a * b * b * x ** (Fr(1, 2) - P - 2 * q) / (1 - 2 * P - 4 * q)
    for i, P, q, a, b in pc:
        c = Lc - (prim(I(brk[i]), P, q, a, b) if i else I(0)); cs.append(c); Lc = c + prim(I(brk[i + 1]), P, q, a, b)
    K = 1 / (1 + (Lc - 2) / H0); assert K > 0
    # P(x)=1-Kx+K/H (2x - sqrt x L);   integral J = int_0^1 (H/w) x^{-1/2} P(x)_+^{5/2} dx ; r_S >= 16 sqrt(K)/(5 pi) * J (x=u^84: 84 u^34 a/b)
    # P decreasing on each piece is not needed: bound P^{5/2} on every panel by the tangent bound at the midpoint, sup via monotone terms
    tot = I(0); N = 1200
    for (i, P, q, a, b), c in zip(pc, cs):
        # substitution x = u^84, exponents integral: x^{e}=u^{84e}
        t0, t1 = I(brk[i]) ** Fr(1, 84) if i else I(0), I(brk[i + 1]) ** Fr(1, 84)
        terms = [(I(1), 0), (-K * (1 + Fr(3) / (1 - 2 * P)), 84), (2 * K / a, 84 + 84 * P), (K * b * b / (1 - 2 * P - 4 * q), 84 - 168 * q)]
        if i: terms.append((-K * c / a, 42 + 84 * P))
        assert all(Fr(e).denominator == 1 for _, e in terms); terms = [(x, int(e)) for x, e in terms]
        val = lambda u: sum((x * u ** e for x, e in terms), I(0))
        # u-panels: from right endpoint, quadratic spacing
        lo0 = t0.lo if i else I(0).lo; T0, T1 = Fr(t0.lo), Fr(t1.hi); us = [T1 - (T1 - T0) * Fr((N - k)**2, N * N) for k in range(N + 1)]
        us = [Fr(int(u * 10**30), 10**30) for u in us[:-1]] + [us[-1]]; us[0] = T0
        # polynomial powers P^2..P^5 as dictionaries
        def pm(A, B):
            o = {}
            for e, x in A.items():
                for f, y in B.items(): o[e + f] = o[e + f] + x * y if e + f in o else x * y
            return o
        P1 = {}
        for x, e in terms: P1[e] = P1[e] + x if e in P1 else x
        P2 = pm(P1, P1); P3 = pm(P2, P1); P4 = pm(P3, P1); P5 = pm(P4, P1); PW = [P2, P3, P4, P5]
        def prims(u):
            U = I(u); pw = {}
            out = []
            for Q in PW: out.append(sum((x * (U ** (35 + e)) / (35 + e) for e, x in Q.items()), I(0)))
            return out
        def ipow(U, n):
            r = I(1); b_ = U
            while n:
                if n & 1: r = r * b_
                b_ = b_ * b_; n >>= 1
            return r
        prims = lambda u: [sum((x * ipow(I(u), 35 + e) / (35 + e) for e, x in Q.items()), I(0)) for Q in PW]
        val = lambda u: sum((x * ipow(I(u), e) for x, e in terms), I(0))
        pr = prims(us[0])
        for k in range(N):
            v = prims(us[k + 1]); m = val((us[k] + us[k + 1]) / 2)
            if not (m > 0): c0 = I(Fr(1, 10**6))
            else: c0 = I(m.sqrt().hi)
            # y^{5/2} <= (5 c y^2+15 y^3/c-5 y^4/c^3+y^5/c^5)/16 for y>=0 and any c>0
            tot = tot + (a / b) * (5 * c0 * (v[0] - pr[0]) + 15 / c0 * (v[1] - pr[1]) - 5 / c0**3 * (v[2] - pr[2]) + 1 / c0**5 * (v[3] - pr[3])) / 16; pr = v
        # nonnegativity of P on the piece: derivative negative (monotone decreasing), checked by monotone terms on panels
        for k in range(N):
            A_, B_ = I(us[k]), I(us[k + 1]); mmin = min(e for _, e in terms if e > 0)
            sup = sum(((x * e) * (ipow(B_, e - mmin) if x > 0 else ipow(A_, e - mmin)) for x, e in terms if e > 0), I(0)); assert sup < 0, (i, k)
    rS = 16 * K.sqrt() * 84 * tot / (5 * PI); assert rS < Fr(100151987, 10**8), rS
    print('tilt lemma: K=%s, integral factor r_S in %s < 1.00151987' % (K, rS)); return Fr(100151987, 10**8), dy, dz, ky, kz

def assemble(RX, rN, tilt, cubic, groups, B, n, u, target):
    rS, dy, dz, ky, kz = tilt; al, d0, c = cubic; k, J = groups
    m3 = Fr(factorial(n + 8), factorial(n - 1)); m5 = Fr(factorial(n + 14), factorial(n - 1)); m = n + 9
    D0 = d0 * m5 * I(B / (d0 * m3)) ** Fr(5, 3)
    chi = 2 * sum(Fr(comb(m + j - 1, j), 2 ** (m + j)) for j in range(n)); l = 2 * n + 9; eta = I(Fr(l * (l + 1), (l - 1) * (l - 2))).sqrt()
    M = 1 + 3 * B + c * eta * chi * d0 * B; Kcl = Fr(3, 5) * (6 * PI * PI) ** Fr(2, 3); q0 = (8 * PI / rN) ** Fr(2, 3) / Kcl
    Y = q0 * I(rS) ** Fr(-2, 3) * (1 + B) ** 2 * M ** Fr(-1, 3); xi = (Fr(1), Fr(3, 4), Fr(9, 16)); dd = (0, dy, dz); kk = (0, ky, kz)
    C = [(1 + B) * ((1 + x / 9)**2 - 1 - 2 * (1 + x / 9) * a + b) + B * (1 + Fr(m, 81)) for x, a, b in zip(xi, dd, kk)]; assert min(C) > 0
    t = Y * (1 - al) / (Y * (1 - al) + k * q0 * M); K = (1 - t) * (Y - D0) + t * q0 * J; assert K > 0 and Y > D0 and t > 0 and t < 1
    assert (1 - t) * sum(x / (1 + x) for x in C) > t / 9 * I(Fr(8, 9)) ** Fr(-2, 3)          # second branch increasing on [0,1]
    A = (1 + C[0] * u) * (1 + C[1] * u) * (1 + C[2] * u); b = 1 - u / 9
    R1 = RX * rN * I(b).sqrt(); R2 = (((1 - t) * I(A) ** Fr(1, 3) + t * I(b) ** Fr(1, 3)) / K) ** Fr(3, 2)
    print('pivot u*=%s: first branch %s, second branch %s, target %s' % (u, R1, R2, float(target))); assert R1 < target and R2 < target
    print('CERTIFIED (given R_X): R_{1,3} <= %s' % float(target))

if __name__ == '__main__':
    t0 = time.time(); dd = sys.argv[1]; RX, B, n, u, target = Fr(sys.argv[2]), Fr(sys.argv[3]), int(sys.argv[4]), Fr(sys.argv[5]), Fr(sys.argv[6])
    cub = check_cubic(dd + '/cubic_3d.json'); gr = check_groups(dd + '/groups_3d.json'); print('  %.0fs' % (time.time() - t0), flush=True)
    rN = check_nash(dd + '/nash.json'); print('  r_N in %s  %.0fs' % (rN, time.time() - t0), flush=True)
    ti = check_tilt(); print('  %.0fs' % (time.time() - t0), flush=True)
    assemble(I(RX), rN, ti, cub, gr, B, n, u, target)
