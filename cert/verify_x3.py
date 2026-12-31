"""Rigorous verifier of the exchange constant R_X from a certificate file (npz of float64 = dyadic numbers).
usage: verify_x3.py cert.npz [nsub]   -- prints certified lower bound kappa (Tbar >= kappa*D) and R_X=1/(2 kappa).
Dimension d=3 (default) or d=2 (key 'dim' in the file): Tbar=T/d is the mean of the directional kinetic energies.
For d=2 the zonal functions are m_l cos(l phi) and the tail sequences are omega_h rho_h^(l-l0) (Poisson kernels)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from collections import defaultdict
from fractions import Fraction as Fr
from math import comb
import tm
from tm import TM, const, var, bernstein, legendre, spline_kernel, U, UP, NT, MON
from algebra import word_data, VERT

def psd_check(X, name):
    """rigorous: floating Cholesky of X - c I with c = 4(n+2) u tr(X) must succeed (Rump/Higham)"""
    n = X.shape[-1]; assert np.array_equal(X, np.swapaxes(X, -1, -2)), name
    t = np.trace(X, axis1=-2, axis2=-1); assert np.all(t >= 0), name
    Y = X - (4 * (n + 2) * U * t)[..., None, None] * np.eye(n)
    np.linalg.cholesky(Y + 0.0)
    return float(np.linalg.eigvalsh(X).min())

class Boxes:
    """sub-boxes of the cells of one patch"""
    def __init__(s, kind, xs, ys, nsx, nsy):
        cells = [(i, j) for i in range(len(xs) - 1) for j in range(len(ys) - 1 if ys is not None else 1)]
        cx = []; hx = []; cy = []; hy = []; ci = []; ux = []; uy = []
        for k, (i, j) in enumerate(cells):
            a, b = xs[i], xs[i + 1]; c, d = (ys[j], ys[j + 1]) if ys is not None else (0., 0.)
            for m in range(nsx):
                for n in range(nsy if ys is not None else 1):
                    h = (b - a) / (2 * nsx); g = (d - c) / (2 * nsy) if ys is not None else 0.
                    cx.append(a + (2 * m + 1) * h); hx.append(h); cy.append(c + (2 * n + 1) * g); hy.append(g); ci.append(k)
                    ux.append(((2 * m + 1) / (2 * nsx), 1 / (2 * nsx))); uy.append(((2 * n + 1) / (2 * nsy), 1 / (2 * nsy)))
        s.cx, s.hx, s.cy, s.hy = map(np.array, (cx, hx, cy, hy)); s.ci = np.array(ci); s.ux = np.array(ux); s.uy = np.array(uy)
        s.nc = len(cells); s.kind = kind; s.line = ys is None; s.nb = len(cx)
        s.x = var(s.cx, s.hx, 0); s.y = var(s.cy, s.hy, 1) if ys is not None else None

def geometry(B, dim=3):
    """shape data as TMs.  L: collinear, x=p.  O: x=r=p/q, cos C = c = -1+y^2.  A: x=r, c=r y/2.   q^-2 = 1+r^2-2rc.
    c[v]: cosines of the angles; kr[v] = (measure density)/(product of the two sides at v)^2; pw[v] = e^{-t_v} (ratio of the two sides at v);
    S[v] = kr (2-2cos)^(-1/2), R[v] = (2+2cos)^(-1/2) for v=A,B; for v=C the same with cos replaced by -cos.   iq2=1/q^2, ip2=1/p^2"""
    x, y, k = B.x, B.y, B.kind; one = const(np.ones(B.nb)); g = {}
    if k == 'L':
        p = x; q = 1 - x; qi = q.inv(); g.update(c=[one, one, -one], kr=[2 * one] * 3, S=None, R=None, pw=[p, q, p * qi], iq2=qi * qi, ip2=lambda: p.inv() * p.inv()); return g
    r = x
    if k == 'O': y2 = y * y; c = y2 - 1; dc = 2 * y; s2 = 2 - y2      # sin^2 C = y^2 s2
    else: c = r * y * .5; dc = r * .5; s2 = 1 - c * c
    D = 1 + r * r - 2 * (r * c); q2 = D.inv(); q = D.powhalf(-1); q3 = q2 * q; q4 = q2 * q2; r2 = r * r; cA = q * (r - c); cB = q * (1 - r * c)
    if dim == 2:      # measure (2/pi) dC, weights q^3, r q^3, q^2
        dC = 2 * s2.powhalf(-1) if k == 'O' else (r * .5) * s2.powhalf(-1); f = dC * float(2 / np.pi); f = TM(f.C, (f.e + 4 * U * f.l1()) * UP)
        g.update(c=[cA, cB, c], kr=[f * q3, f * (r * q3), f * q2], pw=[r * q, q, r], iq2=D, ip2=lambda: D * (r.inv() * r.inv())); return g
    is2 = (2 * s2).powhalf(-1); half = (2 * one).powhalf(-1)
    g['c'] = [cA, cB, c]; g['kr'] = [q4 * dc, r2 * q4 * dc, q2 * dc]; g['pw'] = [r * q, q, r]; g['iq2'] = D
    g['ip2'] = lambda: D * (r.inv() * r.inv())
    if k == 'O': g['S'] = [2 * q3 * (1 + cA).powhalf(1) * is2, 2 * (r * q3) * (1 + cB).powhalf(1) * is2, 2 * q2 * half]
    else: g['S'] = [dc * q3 * (1 + cA).powhalf(1) * is2, dc * (r * q3) * (1 + cB).powhalf(1) * is2, dc * q2 * (2 * (1 + c)).powhalf(-1)]
    g['R'] = [(2 * (1 + cA)).powhalf(-1), (2 * (1 + cB)).powhalf(-1), (2 * (1 - c)).powhalf(-1)]
    return g

def exp_kernel(X, I, als, Li):
    """X: PSD matrix over {y, g_1..g_n} x I, g = Li * (sqrt(2 al) f_al).  returns (beta, K) with K[a][i][j] the coefficient of
    e^{-al_a t} W_ij (i on the longer side), and an error bound for every entry"""
    n = len(als); Q = np.eye((n + 1) * I); Q[I:, I:] = np.kron(Li, np.eye(I)); Y = Q.T @ X @ Q; aQ = np.abs(Q); eY = 16 * (n + 1) * I * U * (aQ.T @ np.abs(X) @ aQ)
    K = np.zeros((n, I, I)); E = np.zeros((n, I, I)); c = np.sqrt(2 * als)
    for b in range(n):
        J = slice((b + 1) * I, (b + 2) * I); K[b] = c[b] * Y[:I, J]; E[b] = c[b] * (eY[:I, J] + 8 * U * np.abs(Y[:I, J]))
        for a in range(n):
            w = c[a] * c[b] / (als[a] + als[b]); H = slice((a + 1) * I, (a + 2) * I); K[b] += w * Y[H, J]; E[b] += w * (eY[H, J] + (8 + 2 * n) * U * np.abs(Y[H, J]))
    return K, E * UP

def main(path, nsub=4, verbose=True, override=None):
    t0 = time.time(); Z0 = np.load(path); Z = {k: Z0[k] for k in Z0.files}
    if override: Z.update(override)
    m, I, Lw, LG = [int(v) for v in Z['ints']]; als = np.array(Z['als'], float); Li = Z['Li']; assert np.all(als == np.round(als)) and np.all(als >= 1); extra = [str(w) for w in Z['extra']] if 'extra' in Z else []
    KX = {k[2:]: Z[k] for k in Z if k.startswith('G_')}       # global Gram matrices
    dim = int(Z['dim']) if 'dim' in Z else 3; assert dim in (2, 3); rho = [float(v) for v in Z['rho']] if dim == 2 else [0.]; nh = len(rho); om = float(1 / nh)
    assert nh * Fr(om) <= 1 and all(0 <= v < 1 for v in rho); rho2 = [v * v for v in rho]      # the numbers rho_h^2 are DEFINED as these floats
    # ---- positivity of every matrix
    mn = {k: psd_check(v, k) for k, v in KX.items()}
    assert KX['cost'][0, 0] == 1.0
    g = -KX['cost'][0, 1:]; Amat = KX['cost'][1:, 1:]
    kern = {}; ex = np.r_[0., als]; names = [('T', l) for l in range(LG + 1)] + [('tail', z) for z in range(2 * nh)] + [('rest', 0), ('rest', 1)]; assert set(KX) == {'cost'} | {'%s%s_%d_%d' % (z, n_, s, l) for z in ('', 'c') for s in (0, 1) for n_, l in names}; beta = {}
    # kernels: constant part (matrix of the forms with k(t)=const) followed by the exponentials
    for s in (0, 1):
        yy = [KX['%s_%d_%d' % (n_, s, l)][:I, :I] for n_, l in names]; b0 = .5 * (yy[0] + yy[0].T); dev = max(np.abs(z - b0).sum() for z in yy); beta[s] = b0 + (dev * 1.01 + 1e-13 * np.trace(b0)) * np.eye(I); beta[s] = .5 * (beta[s] + beta[s].T)
        for z in yy: psd_check(.5 * ((beta[s] - z) + (beta[s] - z).T), 'beta')     # common coefficient of int |y|^2 dominates every block
        for (n_, l) in names:
            K, E = exp_kernel(KX['%s_%d_%d' % (n_, s, l)], I, als, Li); C = KX['c%s_%d_%d' % (n_, s, l)]
            kern[(n_, s, l)] = (np.concatenate([C[None], K]), np.concatenate([0 * C[None], E]))
    def comb_k(a, b):   # difference of kernels
        k = kern[a][0] - kern[b][0]; return k, kern[a][1] + kern[b][1] + 2 * U * np.abs(k)
    def powers(x):      # TMs x^al for the exponents 1..max
        top = int(als.max()); o = [None, x]
        for n_ in range(2, top + 1): o.append(o[n_ // 2] * o[n_ - n_ // 2])
        return [o[int(a)] for a in als]
    def kval(kk, i, j, pw):   # TM of k_ij = k0 + sum k_a pw^al ; pw = powers of the side ratio e^{-t} in [0,1]
        k, err = kk; f = const(np.full(len(pw[0].e), k[0, i, j]))
        for a in range(len(als)): f = f + pw[a] * float(k[a + 1, i, j])
        return TM(f.C, (f.e + 1.01 * err[:, i, j].sum()) * UP)
    npairs = defaultdict(float); pair_abs = 0.; res = 0.; res_poly = 0.; res_word = 0.
    nn = max(I, m + 1); Lp = 0
    patches = int(Z['npatch'])
    # ---- the patches must tile the shape space: O (c=cos C<=0) and A (c>=0) in the coordinates (r,y) of [0,1]^2, L in p of [0,1/2]
    iv = {'O': [], 'A': [], 'L': []}
    for P in range(patches):
        k = str(Z['kind_%d' % P]); x = Z['xs_%d' % P]; iv[k].append((float(x[0]), float(x[-1]))); assert bool(Z['grouped_%d' % P]) or x[0] > 0
    for k in iv:
        w = sorted(iv[k]); assert w[0][0] == 0 and w[-1][1] == (.5 if k == 'L' else 1.) and all(a[1] == b[0] for a, b in zip(w, w[1:])), 'patches do not tile'
    PM = defaultdict(float); PE = 0.0   # pair coefficients (coefficient of M_l) and total error (in units of l^2 M_1)
    for P in range(patches):
        kind = str(Z['kind_%d' % P]); grouped = bool(Z['grouped_%d' % P]); xs = Z['xs_%d' % P]; ys = Z['ys_%d' % P] if ('ys_%d' % P) in Z else None; dx, dy = [int(v) for v in Z['deg_%d' % P]]
        assert np.all(np.diff(xs) > 0) and (ys is None or (np.all(np.diff(ys) > 0) and ys[0] == 0 and ys[-1] == 1))
        wd = word_data(m, I, Lw, grouped, tuple(extra)); Lp = max(Lp, wd.Lp)
        L = [Z['L_%d_%d' % (P, b)] for b in range(len(wd.F))] if not override else []
        for b, X in enumerate(L): psd_check(X, 'L_%d_%d' % (P, b))
        # ---- fitted Bernstein coefficients from float interpolation
        nb = (dx + 1) * (dy + 1); B = Boxes(kind, xs, ys, nsub, nsub); G = geometry(B, dim); nc = B.nc
        assert all(X.shape[0] == nc * nb for X in L)
        def functions(BB_, G_):
            t = [powers(w_) for w_ in G_['pw']]
            one = const(np.ones(BB_.nb)); f = {}
            for v in range(3):
                if kind == 'L':
                    for s in (0, 1):
                        for i in range(I):
                            for j in range(I):
                                F = 0 * one
                                for e in (0, 1): F = F + kval(kern[('rest', s, e)], i, j, t[v]) * (1. if (v < 2 or e == 0) else -1.)
                                f[(s, v, i, j)] = F
                    continue
                if dim == 2:
                    ca = G_['c'][v]; CH = [one, ca]
                    while len(CH) < LG + 3: CH.append(2 * (ca * CH[-1]) - CH[-2])
                    cos2 = 2 * (ca * ca) - 1; PO = {}
                    for h in range(nh):       # sum_{j>=0} 2 rho^(2j) cos((l0+2j)phi) = 2 (cos l0 phi - rho^2 cos (l0-2)phi) / (1-2 rho^2 cos 2phi+rho^4)
                        x_ = rho2[h]; den = 1 - cos2 * (2 * x_) + x_ * x_; den = TM(den.C, den.e + 4 * U); di = den.inv()
                        for e in (0, 1): l0 = LG + 1 if (LG + 1) % 2 == e else LG + 2; PO[e, h] = 2 * ((CH[l0] - x_ * CH[l0 - 2]) * di) * om
                    for s in (0, 1):
                        for i in range(nn):
                            for j in range(nn):
                                if (i >= I or j >= I) and (i > m or j > m): continue
                                F = 0 * one
                                if i < I and j < I:
                                    for l in range(LG + 1): F = F + CH[l] * kval(comb_k(('T', s, l), ('rest', s, l % 2)), i, j, t[v]) * float(2 if l else 1)
                                    for h in range(nh):
                                        for e in (0, 1): F = F + PO[e, h] * kval(comb_k(('tail', s, e + 2 * h), ('rest', s, e)), i, j, t[v])
                                if i <= m and j <= m: F = F + ca * float(2 * Amat[i, j])
                                f[(s, v, i, j)] = F * G_['kr'][v]
                    continue
                cc = G_['c'][v] if v < 2 else -G_['c'][v]; PL = legendre(cc, LG); sg = [(1 if (v < 2 or l % 2 == 0) else -1) for l in range(LG + 1)]
                sumP = PL[0]; sumM = PL[0]
                for l in range(1, LG + 1): sumP = sumP + PL[l]; sumM = sumM + PL[l] * (-1.) ** l
                Ks = G_['S'][v] - G_['kr'][v] * sumP; Kr = G_['kr'][v] * (G_['R'][v] - sumM)
                for s in (0, 1):
                    for i in range(nn):
                        for j in range(nn):
                            if (i >= I or j >= I) and (i > m or j > m): continue
                            F = 0 * one
                            if i < I and j < I:
                                for l in range(LG + 1): F = F + PL[l] * kval(comb_k(('T', s, l), ('rest', s, l % 2)), i, j, t[v]) * float(sg[l] * (2 * l + 1))
                                F = F * G_['kr'][v]
                                for e in (0, 1):
                                    l0 = LG + 1 if (LG + 1) % 2 == e else LG + 2; sn = 1. if e == 0 else -1.
                                    w = (Ks + sn * Kr) if v < 2 else (Kr + sn * Ks)
                                    F = F + w * kval(comb_k(('tail', s, e), ('rest', s, e)), i, j, t[v]) * (.5 * (2 * l0 + 1))
                            if i <= m and j <= m: F = F + G_['c'][v] * G_['kr'][v] * float(3 * Amat[i, j])
                            f[(s, v, i, j)] = F
            return f
        f = functions(B, G); one = const(np.ones(B.nb))
        # ---- polynomial fit on each cell from the TMs themselves (values at interpolation points), any fit is admissible
        ch = lambda d: (1 - np.cos((np.arange(d + 1) + .5) * np.pi / (d + 1))) / 2
        px, py = ch(dx), ch(dy) if ys is not None else np.array([.5])
        Bm = lambda d, z: np.array([[comb(d, i) * zz ** i * (1 - zz) ** (d - i) for i in range(d + 1)] for zz in z])
        Tr = np.kron(np.linalg.inv(Bm(dx, px)), np.linalg.inv(Bm(dy, py)) if ys is not None else np.eye(1))
        ptx = np.repeat(px, len(py)); pty = np.tile(py, len(px))
        cells = [(i, j) for i in range(len(xs) - 1) for j in range(len(ys) - 1 if ys is not None else 1)]
        Q = Boxes.__new__(Boxes); Q.kind = kind; Q.line = ys is None; Q.nb = nc * nb
        Q.cx = np.concatenate([xs[i] + (xs[i + 1] - xs[i]) * ptx for i, j in cells]); Q.hx = 0 * Q.cx; Q.cy = np.concatenate([ys[j] + (ys[j + 1] - ys[j]) * pty for i, j in cells]) if ys is not None else 0 * Q.cx; Q.hy = 0 * Q.cy
        Q.x = var(Q.cx, 0., 0); Q.y = var(Q.cy, 0., 1) if ys is not None else None; fp = functions(Q, geometry(Q, dim))
        BX = bernstein(var(B.ux[:, 0], B.ux[:, 1], 0), dx); BY = bernstein(var(B.uy[:, 0], B.uy[:, 1], 1), dy) if ys is not None else [one]
        BB = [bx_ * by_ for bx_ in BX for by_ in BY]
        area = 4 * B.hx * (B.hy if ys is not None else .5)      # box measure
        q2 = G['iq2']; iq, eq = q2.integral(); jac = B.hx * (B.hy if ys is not None else .5); boundq = (iq + eq) * jac * UP
        # bounds of int |W| over boxes: D_AB weight area, D_BC weight int 1/q^2  (see text)
        coef = {}; diag = {}; cellloss = {}
        for key, F in f.items():
            s, v, i, j = key; val = fp[key].C[:, 0].reshape(nc, nb); C = val @ Tr.T; coef[key] = C
            R = F
            for n in range(nb): R = R - BB[n] * C[B.ci, n]
            sup = R.bound(); hi, hj = 2 * i + 1, 2 * j + 1
            Wp = [hi * area, np.minimum(hi * area, hj * boundq), hi * boundq][v]
            Wf = [hi * .5 * (area + boundq), hi * hj * .5 * (area + boundq), hi * .5 * (area + boundq)][v]
            W = Wp if s == 1 else Wf + Wp
            cellloss[key] = np.bincount(B.ci, sup * W, nc); res_poly += float(np.sum(sup * W)) * UP; diag[key] = (float(np.sum(sup * W)), float(sup.max()), int(np.argmax(sup * W)))
        if '-v' in sys.argv:
            for key, d_ in sorted(diag.items(), key=lambda z: -z[1][0])[:4]: print('    ', key, 'loss %.2e sup %.2e' % d_[:2], 'box x %.4f y %.4f h %.4f %.4f' % (B.cx[d_[2]], B.cy[d_[2]], B.hx[d_[2]], B.hy[d_[2]]))
        if override and '-m' in sys.argv:
            tl = sum(np.zeros(1)) + 0; TT = np.zeros(nc)
            for key, r_ in cellloss.items(): TT += r_
            print(np.array2string(TT.reshape(len(xs) - 1, -1) * 1e6, precision=0, suppress_small=True, max_line_width=200))
        if override: print('patch', P, kind, 'nodes', nc * nb, 'cumulative loss %.3e' % res_poly, flush=True); continue
        # ---- integrals of Bernstein polynomials against 1, 1/q^2, 1/p^2
        sides = wd.sides; Is = {}; Ie = {}
        for sd in sides:
            w = one if sd == 'AB' else (q2 if sd == 'BC' else None)
            if w is None: w = G['ip2']()
            V = np.zeros((nc, nb)); E = np.zeros((nc, nb))
            for n in range(nb):
                a, b = (BB[n] * w).integral(); np.add.at(V[:, n], B.ci, a * jac); np.add.at(E[:, n], B.ci, (b + 8 * U * np.abs(a)) * jac * UP)
            Is[sd] = V; Ie[sd] = E + 1e-14 * np.abs(V)
        # ---- word identities at every control node
        nW = len(wd.names); tot = np.zeros((nc * nb, nW)); mag = np.zeros((nc * nb, nW))
        for key, C in coef.items():
            for w, x in wd.CV[key].items(): tot[:, w] += C.ravel() * x; mag[:, w] += np.abs(C.ravel() * x)
        for X, F in zip(L, wd.F):
            r, i, j, x = F; 
            np.add.at(tot.T, r, (X[:, i, j] * x[None, :]).T); np.add.at(mag.T, r, np.abs(X[:, i, j] * x[None, :]).T)
        rnd = 4e-13 * mag
        for w, name in enumerate(wd.names):
            na, nb_, ncn = map(name.count, 'ABC'); st = ''.join(sorted(set(name)))
            if len(st) == 3:
                r = np.abs(tot[:, w]) + rnd[:, w]
                up = lambda sd: (Is[sd] + Ie[sd]).ravel()
                if grouped: bd = nb_ * (na + ncn) * (na * up('AB') + ncn * up('BC'))
                else:      # telescope the letter C (against A,B), then the pair word AB
                    bd = ncn * (na + nb_) * (na * up('AC') + nb_ * up('BC')) + min(na, nb_) ** 2 * up('AB')
                    b2 = nb_ * (na + ncn) * (na * up('AB') + ncn * up('BC')) + min(na, ncn) ** 2 * up('AC'); bd = np.minimum(bd, b2)
                res_word += float(np.sum(r * bd)) * UP
            else:
                l = len(name) // 2; V = Is[st].ravel(); PM[l] += float(np.sum(tot[:, w] * V)); PE += l * l * float(np.sum((np.abs(tot[:, w]) + rnd[:, w]) * Ie[st].ravel() + rnd[:, w] * np.abs(V)) + 1e-13 * np.sum(np.abs(tot[:, w] * V)))
        if verbose: print('patch %d kind %s grouped %d cells %d: cumulative losses poly %.3e word %.3e  %.0fs' % (P, kind, grouped, nc, res_poly, res_word, time.time() - t0), flush=True)
    if override: return res_poly
    # ---- gain and Bessel pair terms
    def q_add(l, c):
        nonlocal PE
        if l > 0: PM[l] += c; PE += 4 * U * l * l * abs(c)
    for i in range(m + 1): q_add(i, -g[i]); q_add(i + 1, -g[i])
    for s in (0, 1):
        for i in range(I):
            for j in range(I):
                co = defaultdict(float)
                for a in (i + j + 1, abs(i - j)): co[a] += .5
                r2 = defaultdict(float)
                for a, c in co.items(): r2[a] += c / 2; r2[a + 1] += c / 4; r2[abs(a - 1)] += c / 4
                if s == 0:
                    o = defaultdict(float, co)
                    for a, c in r2.items(): o[a] -= c
                    r2 = o
                for l, c in r2.items(): q_add(l, 2 * c * beta[s][i, j])
    Lm = max(PM); P = [-PM.get(l, 0.) for l in range(Lm + 1)]
    # P(r)=sum P_l q_l(r); with z=r^2: q_l=(T_l(2z-1)-(-1)^l)/2.  exact polynomial division by z over Q
    T = [[Fr(1)], [Fr(-1), Fr(2)]]
    for l in range(2, Lm + 1):
        a = [Fr(0)] * (l + 1)
        for k, c in enumerate(T[-1]): a[k] -= 2 * c; a[k + 1] += 4 * c
        for k, c in enumerate(T[-2]): a[k] -= c
        T.append(a)
    H = [Fr(0)] * Lm
    for l in range(1, Lm + 1):
        assert T[l][0] == (-1) ** l
        for k in range(1, l + 1): H[k - 1] += Fr(P[l]) * T[l][k] / 2
    # minimum over z in [0,1] of sum H_k z^k by exact Bernstein subdivision
    def bern_min(h, a, b):
        d = len(h) - 1; c = [sum(h[k] * comb(k, i) * a ** (k - i) * (b - a) ** i for k in range(i, d + 1)) for i in range(d + 1)]
        return min(sum(Fr(comb(i, k), comb(d, k)) * c[k] for k in range(i + 1)) for i in range(d + 1))
    kap0 = min(bern_min(H, Fr(i, 256), Fr(i + 1, 256)) for i in range(256))
    tot = res_poly + res_word + PE; kap = float(kap0) - tot * UP - 1e-15
    print('polynomial coefficients', [float(h) for h in H]); print('kappa0 = %.8f, losses: kernel fit %.3e, words %.3e, pair rounding %.3e' % (float(kap0), res_poly, res_word, PE))
    print('smallest eigenvalue of a global Gram matrix %.2e' % min(mn.values()))
    dn = np.floor(kap * 1e8) / 1e8; up_ = np.ceil(.5 / kap * (1 + 1e-14) * 1e8) / 1e8      # printed values are rounded outwards
    print('CERTIFIED (d=%d): Tbar >= kappa*D with kappa = %.8f, R_X <= %.8f   (%.0fs)' % (dim, dn, up_, time.time() - t0))
    return .5 / kap

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
