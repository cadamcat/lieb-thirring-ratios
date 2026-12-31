"""Independent end-to-end test of a certificate on explicit states (no use of word reduction, of the solver, or of Taylor models).
For a rotation invariant state the inequality chain is an identity up to the kernel fit error:
   sum_i g_i m_i - <A,c> - sum_b <X_b,S_b> - int <L(T),Gram_T> dT  =  kappa0 * D  (+- fit loss).
Every trace is computed from explicit matrices of the three projections; kernels from the double sum over the Gram matrices.
States: 'gauss' (one orbital), 'rat' (one orbital, F=(1+k^2)^-2), 'ho4' (harmonic oscillator shells s+p, 4 orbitals)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from algebra import word_data, VERT
from math import comb
B3 = lambda x: np.where(np.abs(x) < 1, 2/3 - x*x + np.abs(x)**3/2, np.where(np.abs(x) < 2, (2 - np.abs(x))**3/6, 0.))

def state(name, dim=3):
    if name == 'ho3':      # plane: oscillator shells s + p_x, p_y
        def F(k):
            e = np.exp(-(k**2).sum(-1)/4); M = np.zeros(k.shape[:-1] + (3, 3), complex); M[..., 0, 0] = 1
            for a in range(2):
                M[..., 0, a+1] = M[..., a+1, 0] = -1j*k[..., a]/np.sqrt(2)
                for b in range(2): M[..., a+1, b+1] = (a == b) - k[..., a]*k[..., b]/2
            return M*e[..., None, None]
        return 3, F, 13.
    if dim == 2: assert name in ('gauss', 'rat')
    if name == 'gauss': return 1, lambda k: np.exp(-(k**2).sum(-1)/2)[..., None, None], 9.
    if name == 'rat': return 1, lambda k: (1/(1 + (k**2).sum(-1))**2)[..., None, None], 40.
    def F(k):
        e = np.exp(-(k**2).sum(-1)/4); M = np.zeros(k.shape[:-1] + (4, 4), complex); M[..., 0, 0] = 1
        for a in range(3):
            M[..., 0, a+1] = M[..., a+1, 0] = -1j*k[..., a]/np.sqrt(2)
            for b in range(3): M[..., a+1, b+1] = (a == b) - k[..., a]*k[..., b]/2
        return M*e[..., None, None]
    return 4, F, 13.
def gl(n, a, b): x, w = np.polynomial.legendre.leggauss(n); return a + (b-a)*(x+1)/2, w*(b-a)/2

def main(path, name, ng=3, nz=40):
    Z = np.load(path); m, I, Lw, LG = [int(v) for v in Z['ints']]; als = [float(a) for a in Z['als']]; na = len(als); extra = tuple(str(w) for w in Z['extra'])
    dim = int(Z['dim']) if 'dim' in Z.files else 3; rho_ = list(Z['rho']) if dim == 2 else [0]; nh = len(rho_); n, F, zmax = state(name, dim); XC = Z['G_cost']; g = -XC[0, 1:]; Am = XC[1:, 1:]
    dT = lambda t: np.maximum(t, 0)
    # singular values / pair moments from explicit F along the z axis
    z, w = gl(400, 0, zmax); k = np.zeros((400, 3)); k[:, 2 if dim == 3 else 0] = z; sv = np.clip(np.linalg.svd(F(k), compute_uv=False), 0, 1); th = np.arccos(sv); D0 = np.sum(w*z*(sv**2).sum(1))
    mom = lambda f: np.sum(w*z*f.sum(1))/D0
    h = [np.cos((2*i+1)*th) for i in range(max(I, m+1))]
    gain = sum(g[i]*mom(sv*h[i]) for i in range(m+1))
    P_leg = lambda l, c: np.polynomial.legendre.legval(c, np.eye(LG+1)[l])
    # impulse responses g_0 = delta, g_a = sqrt(2 al) e^{-al s} 1_{s>0}, then the stored basis change Li; correlations by numerical quadrature
    B_ = np.eye(na+1); B_[1:, 1:] = Z['Li']; xs_, ws_ = gl(200, 0, 1)
    def corr(r, s_, t):      # int g_r(x) g_s(x+t) dx for t>0  (r sits at the larger log-scale)
        if s_ == 0: return 0*t
        if r == 0: return np.sqrt(2*als[s_-1])*np.exp(-als[s_-1]*t)
        T_ = 60/(als[r-1]+als[s_-1]); u_ = T_*xs_**3; w_ = T_*3*xs_**2*ws_; return sum(w_*2*np.sqrt(als[r-1]*als[s_-1])*np.exp(-als[r-1]*u_-als[s_-1]*u_))*np.exp(-als[s_-1]*t)
    def kern_tab(X):
        Y = np.einsum('ab,aicj,cd->bidj', B_, X.reshape(na+1, I, na+1, I), B_); amp = np.zeros((na+1, I, I)); t0 = np.zeros(1)
        for s_ in range(1, na+1): amp[s_] = sum(Y[r, :, s_, :]*corr(r, s_, t0)[0] for r in range(na+1))
        return lambda t: sum(np.exp(-als[s_-1]*t)[..., None, None]*amp[s_] for s_ in range(1, na+1))
    KT = {}; beta = {}
    for s in (0, 1):
        bs = []
        for nm in ['T_%d_%d' % (s, l) for l in range(LG+1)]+['%s_%d_%d' % (k_, s, e) for k_, ne_ in (('tail', 2*nh), ('rest', 2)) for e in range(ne_)]:
            X = Z['G_'+nm]; Xc = Z['G_c'+nm]; k_, s_, l_ = nm.split('_'); bs.append(X[:I, :I]); f_ = kern_tab(X); KT[k_, s, int(l_)] = (lambda t, f_=f_, Xc=Xc: f_(t)+Xc)
        beta[s] = bs[0]; print(' common delta coefficient, spread between blocks %.1e' % max(np.abs(b_-bs[0]).max() for b_ in bs))
    cost = 0.; glob = {}; loc = 0.; locmin = 1.; cmat = np.zeros((m+1, m+1))
    for P in range(int(Z['npatch'])):
        kind = str(Z['kind_%d' % P]); grouped = bool(Z['grouped_%d' % P]); xs = Z['xs_%d' % P]; ys = Z['ys_%d' % P] if 'ys_%d' % P in Z.files else np.array([0., 1.]); dx, dy = [int(v) for v in Z['deg_%d' % P]]; line = kind == 'L'
        wd = word_data(m, I, Lw, grouped, extra); L = [Z['L_%d_%d' % (P, b)] for b in range(len(wd.blocks))]; nb = (dx+1)*(dy+1); ci = -1
        Ulist = sorted({w_ for *_, B in wd.blocks for u in B for w_ in u}, key=len)
        for i in range(len(xs)-1):
            for j in range(len(ys)-1 if not line else 1):
                ci += 1; gx, wx = gl(ng, 0, 1); gy, wy = gl(ng, 0, 1) if not line else (np.array([0.]), np.array([1.]))
                X_, Y_ = np.meshgrid(gx, gy, indexing='ij'); WT = np.outer(wx, wy).ravel()*(xs[i+1]-xs[i])*((ys[j+1]-ys[j]) if not line else 1); u = X_.ravel(); v = Y_.ravel(); x = xs[i]+(xs[i+1]-xs[i])*u; y = ys[j]+(ys[j+1]-ys[j])*v
                Bx = np.array([comb(dx, a)*u**a*(1-u)**(dx-a) for a in range(dx+1)]); By = np.array([comb(dy, a)*v**a*(1-v)**(dy-a) for a in range(dy+1)]) if not line else np.ones((1, len(u))); BB = np.einsum('at,bt->abt', Bx, By).reshape(nb, -1)
                def pq(x, y):
                    if line: return x, 1-x
                    c_ = -1+y*y if kind == 'O' else x*y/2; q_ = 1/np.sqrt(1+x*x-2*x*c_); return x*q_, q_
                p, q = pq(x, y); h_ = 1e-5
                if line: rho = 2+0*p
                else: J = [[(a_-b_)/(2*h_) for a_, b_ in zip(pq(x+h_, y), pq(x-h_, y))], [(a_-b_)/(2*h_) for a_, b_ in zip(pq(x, y+h_), pq(x, y-h_))]]; rho = p*q*np.abs(J[0][0]*J[1][1]-J[0][1]*J[1][0])
                nt = len(p); cX = np.clip((1+p*p-q*q)/(2*p), -1, 1)
                # z-quadrature: [0,zmax] and [zmax,zmax/p]
                a1, b1 = gl(nz, 0, 1); hi = np.minimum(zmax/p, 60*zmax); zz = np.concatenate([zmax*a1*np.ones((nt, 1)), zmax+(hi-zmax)[:, None]*a1], 1); wz = np.concatenate([zmax*b1*np.ones((nt, 1)), (hi-zmax)[:, None]*b1], 1)*zz/D0
                pts = [np.zeros((nt, 2*nz, 3)) for _ in range(3)]; pts[1][..., 0] = zz; pts[2][..., 0] = p[:, None]*cX[:, None]*zz; pts[2][..., 1] = p[:, None]*np.sqrt(1-cX**2)[:, None]*zz
                G = np.zeros((nt, 2*nz, 3*n, 3*n), complex)
                for a in range(3):
                    for b in range(3): G[..., a*n:(a+1)*n, b*n:(b+1)*n] = F(pts[b]-pts[a])
                R = {}
                for a, nm in enumerate('ABC'): M = np.zeros_like(G); M[..., a*n:(a+1)*n, :] = G[..., a*n:(a+1)*n, :]; R[nm] = M
                E = np.eye(3*n); Rf = {k_: E-2*M for k_, M in R.items()}
                def word(w_):
                    M = np.broadcast_to(E, G.shape)
                    for ch in w_: M = M@Rf[ch]
                    return M
                WM = {w_: word(w_) for w_ in Ulist}; WR = {w_: word(w_[::-1]) for w_ in Ulist}
                DD = lambda a, s: R[a] if s > 0 else E-R[a]
                sc = np.einsum('t,tz->tz', WT, wz)
                for bi, (a, s, b, t, Bas) in enumerate(wd.blocks):
                    O = np.stack([DD(a, s)@sum(float(c)*WM[w_] for w_, c in u_.items())@DD(b, t) for u_ in Bas]); Q = np.stack([sum(float(c)*WR[w_] for w_, c in u_.items()) for u_ in Bas])
                    Gr = np.real(np.einsum('itzmn,jtznm->tzij', O, Q, optimize=True)); LT = np.einsum('at,aij->tij', BB, L[bi][ci*nb:(ci+1)*nb]); loc += np.einsum('tz,tij,tzij->', sc, LT, Gr, optimize=True); locmin = min(locmin, np.linalg.eigvalsh(np.einsum('tz,tzij->ij', sc, Gr)).min())
                # words W^s_ij(v)
                site = {'A': 0, 'B': 1, 'C': 2}; cv = [cX, (1+q*q-p*p)/(2*q), (p*p+q*q-1)/(2*p*q)]; kap = [rho/p**2, rho/q**2, rho/(p*q)**2] if not line else [rho]*3; kap = kap if line or dim == 3 else [2/np.pi*rho/(p*q)/(a_*b_*np.sqrt(1-cv[2]**2)) for a_, b_ in ((1, p), (1, q), (p, q))]; tv = [-np.log(p), -np.log(q), np.log(q/p)]
                nn = max(I, m+1)
                def hF(a, b):     # h_i[V_a^* V_b]
                    f = F(pts[site[b]]-pts[site[a]]); ff = f@np.conj(np.swapaxes(f, -1, -2)); o = [f, 4*ff@f-3*f]
                    for i_ in range(2, nn): o.append((4*ff-2*np.eye(n))@o[-1]-o[-2])
                    return f, o
                for vi, (vv, big, sm) in enumerate(VERT):
                    f1, H1 = hF(big, vv); f2, H2 = hF(vv, sm); f3 = F(pts[site[big]]-pts[site[sm]]); f1b, H1b = hF(vv, big); f2b, H2b = hF(vv, sm); ct = lambda M: np.conj(np.swapaxes(M, -1, -2))
                    full = np.array([[np.real(np.einsum('tzab,tzbc,tzca->tz', H1[i_], H2[j_], f3, optimize=True)) for j_ in range(nn)] for i_ in range(nn)])
                    plus = np.array([[np.real(np.einsum('tzab,tzcb,tzcd,tzad->tz', H1b[i_], np.conj(f1b), H2b[j_], np.conj(f2b), optimize=True)) for j_ in range(nn)] for i_ in range(nn)])
                    Wv = {2: np.einsum('tz,ijtz->ijt', sc, full), 1: np.einsum('tz,ijtz->ijt', sc, plus)}; Wv[0] = Wv[2]-Wv[1]
                    if not line: cmat += np.einsum('t,ijt->ij', dim*cv[vi]*kap[vi], Wv[2][:m+1, :m+1])
                    for s in (0, 1):
                        W = Wv[s][:I, :I]; ev = lambda K, wt: np.einsum('t,tij,ijt->', wt, K(tv[vi]), W)
                        if line:
                            for e in (0, 1): sg = 1 if vi < 2 else (1 if e == 0 else -1); glob['rest', s, e] = glob.get(('rest', s, e), 0)+ev(KT['rest', s, e], .5*sg*kap[vi])
                        else:
                            c = cv[vi]
                            for l in range(LG+1):
                                wt = ((2*l+1)*P_leg(l, c) if dim == 3 else (1+(l > 0))*np.cos(l*np.arccos(np.clip(c, -1, 1))))*kap[vi]; glob['T', s, l] = glob.get(('T', s, l), 0)+ev(KT['T', s, l], wt); glob['rest', s, l % 2] = glob.get(('rest', s, l % 2), 0)-ev(KT['rest', s, l % 2], wt)
                            if dim == 2:
                                for e in (0, 1):
                                    l0 = LG+1 if (LG+1) % 2 == e else LG+2; ph = np.arccos(np.clip(c, -1, 1))
                                    for h_ in range(nh): wt = sum(2*rho_[h_]**(l_-l0)*np.cos(l_*ph) for l_ in range(l0, l0+500, 2))/nh*kap[vi]; glob['tail', s, e+2*h_] = glob.get(('tail', s, e+2*h_), 0)+ev(KT['tail', s, e+2*h_], wt); glob['rest', s, e] = glob.get(('rest', s, e), 0)-ev(KT['rest', s, e], wt)
                                continue
                            for e in (0, 1):
                                l0 = LG+1 if (LG+1) % 2 == e else LG+2; K = lambda x_: (2-2*np.minimum(x_, 1-1e-15))**-.5-sum(P_leg(l, x_) for l in range(LG+1)); wt = (2*l0+1)*.5*(K(c)+(1 if e == 0 else -1)*K(-c))*kap[vi]
                                val = ev(KT['tail', s, e], wt); glob['tail', s, e] = glob.get(('tail', s, e), 0)+val; glob['rest', s, e] = glob.get(('rest', s, e), 0)-ev(KT['rest', s, e], wt)
    for s in (0, 1): glob['b', s] = sum(beta[s][i, j]*mom(h[i]*h[j]*(sv**2 if s == 1 else 1-sv**2)) for i in range(I) for j in range(I))
    cost = np.sum(Am*cmat); res = gain-cost-sum(glob.values())-loc
    print('state', name, 'orbitals', n); print(' kernel parts', {k_: round(float(v_), 5) for k_, v_ in glob.items()})
    print(' field test value (Tbar/D >=) %.6f ; global %.6f ; local %.6f ; difference = %.7f  (must equal kappa0 up to the fit loss)' % (gain-cost, sum(glob.values()), loc, res)); print(' cost matrix c_ij', np.round(cmat, 6).tolist())
    return res
if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3, int(sys.argv[4]) if len(sys.argv) > 4 else 40)
