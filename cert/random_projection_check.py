"""Second, independent (floating point) check of a certificate: no word algebra, no Taylor models, no solver output beyond the file.
At quadrature points of the shape space the full integrand
     sum_{v,s,i,j} f^{s,v}_{ij} W^s_{ij}(v) + sum <L^{ab,st}, Gr^{ab,st}>
is evaluated on random triples of projections in C^N, as matrices.  The certificate claims that it is a function of the three pairs only:
     sum_l ( alpha_l N((AB)^l) + beta_l N((BC)^l) + gamma_l N((AC)^l) ),      N((ab)^l) = sum_j q_l(r_j).
The coefficients are fitted on some triples and tested on others; then they are integrated with the weights 1, 1/q^2, 1/p^2 and added to
the gain and delta terms.  The result must be the polynomial H(z) = kappa0.   usage: random_projection_check.py cert.npz [nq] [seed]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from math import comb
from algebra import word_data
def gl(n, a, b): x, w = np.polynomial.legendre.leggauss(n); return a+(b-a)*(x+1)/2, w*(b-a)/2
def main(path, nq=5, seed=1, ntr=480, N=7):
    rng = np.random.default_rng(seed); Z = np.load(path); m, I, Lw, LG = [int(v) for v in Z['ints']]; als = Z['als']; na = len(als); extra = tuple(str(w) for w in Z['extra']); nn = max(I, m+1); dim = int(Z['dim']) if 'dim' in Z.files else 3; rho = list(Z['rho']) if dim == 2 else [0]; nh = len(rho)
    B_ = np.eye(na+1); B_[1:, 1:] = Z['Li']; Am = Z['G_cost'][1:, 1:]; g = -Z['G_cost'][0, 1:]
    amp = {}; beta = []
    for s in (0, 1):
        for nm in ['T_%d_%d' % (s, l) for l in range(LG+1)]+['%s_%d_%d' % (k, s, e) for k, ne in (('tail', 2*nh), ('rest', 2)) for e in range(ne)]:
            Y = np.einsum('ab,aicj,cd->bidj', B_, Z['G_'+nm].reshape(na+1, I, na+1, I), B_); A = np.zeros((na+1, I, I)); A[0] = Z['G_c'+nm]
            for b in range(1, na+1): A[b] = np.sqrt(2*als[b-1])*Y[0, :, b, :]+sum(2*np.sqrt(als[a-1]*als[b-1])/(als[a-1]+als[b-1])*Y[a, :, b, :] for a in range(1, na+1))
            k, s_, l_ = nm.split('_'); amp[k, s, int(l_)] = A
        beta.append(Z['G_rest_%d_0' % s][:I, :I])
    K = lambda key, x: amp[key][0]+sum(x**al*amp[key][a+1] for a, al in enumerate(als))         # x = ratio shorter/longer side
    # random triples of projections with overlaps of all sizes, matrices of size N
    trip = []
    for _ in range(ntr):
        P = []; base = np.linalg.qr(rng.normal(size=(N, N))+1j*rng.normal(size=(N, N)))[0]
        for _s in range(3): q = np.linalg.qr(base[:, :int(rng.integers(1, 3))]+rng.uniform(.1, 1.2)*(rng.normal(size=(N, 2))+1j*rng.normal(size=(N, 2)))[:, :1])[0]; P.append(q@q.conj().T)
        trip.append(P)
    trip = np.array(trip); E = np.eye(N); PR = {c: trip[:, i] for i, c in enumerate('ABC')}; RR = {c: E-2*x for c, x in PR.items()}
    ql = lambda l, r: .5*(np.cos(2*l*np.arccos(np.clip(r, 0, 1)))-(-1)**l); Lp = 2*I
    pairs = {}
    for ab in ('AB', 'BC', 'AC'):
        w = np.linalg.eigvalsh(PR[ab[0]]@PR[ab[1]]@PR[ab[0]]); r = np.sqrt(np.clip(w, 0, 1)); pairs[ab] = np.stack([ql(l, r).sum(1) for l in range(1, Lp+1)], 1)
    def wrd(w):
        M = np.broadcast_to(E, trip.shape[:1]+(N, N))
        for ch in w: M = M@RR[ch]
        return M
    VER = [('A', 'B', 'C'), ('B', 'A', 'C'), ('C', 'B', 'A')]; W = {}
    for vi, (v, big, sm) in enumerate(VER):       # Y_i(k)=D_v^s P_k (R_v R_k)^i P_v
        Yb = [PR[big]@np.linalg.matrix_power(RR[v]@RR[big], i)@PR[v] for i in range(nn)]; Ys = [PR[sm]@np.linalg.matrix_power(RR[v]@RR[sm], i)@PR[v] for i in range(nn)]
        for s, D in ((1, PR[v]), (0, E-PR[v])):
            W[s, vi] = np.array([[np.real(np.einsum('tab,tbc,tac->t', D, Ys[j], np.conj(Yb[i]))) for j in range(nn)] for i in range(nn)])
    P_leg = lambda l, c: np.polynomial.legendre.legval(c, np.eye(LG+2)[l]); PM = np.zeros(Lp); worst = 0.; npt = 0
    grams = {}
    for grouped in (False, True):
        wd = word_data(m, I, Lw, grouped, extra); G = []
        for (a, s, b, t, Bas) in wd.blocks:
            Da = PR[a] if s > 0 else E-PR[a]; Db = PR[b] if t > 0 else E-PR[b]; O = np.stack([Da@sum(float(c)*wrd(w_) for w_, c in u.items())@Db for u in Bas]); G.append(np.real(np.einsum('itab,jtab->tij', O, np.conj(O), optimize=True)))
        grams[grouped] = G
    for P in range(int(Z['npatch'])):
        kind = str(Z['kind_%d' % P]); grouped = bool(Z['grouped_%d' % P]); xs = Z['xs_%d' % P]; line = kind == 'L'; ys = Z['ys_%d' % P] if not line else np.array([0., 1.]); dx, dy = [int(v) for v in Z['deg_%d' % P]]; ci = -1; nb = (dx+1)*(dy+1); L = [Z['L_%d_%d' % (P, b)] for b in range(len(grams[grouped]))]
        for i in range(len(xs)-1):
            for j in range(len(ys)-1):
                ci += 1; gx, wx = gl(nq+3, 0, 1); gy, wy = gl(nq+3, 0, 1) if not line else (np.array([0.]), np.array([1.]))
                for u, wu in zip(gx, wx):
                    for v, wv in zip(gy, wy):
                        x = xs[i]+(xs[i+1]-xs[i])*u; y = ys[j]+(ys[j+1]-ys[j])*v; wt = wu*wv*(xs[i+1]-xs[i])*((ys[j+1]-ys[j]) if not line else 1)
                        bx = np.array([comb(dx, a)*u**a*(1-u)**(dx-a) for a in range(dx+1)]); by = np.array([comb(dy, a)*v**a*(1-v)**(dy-a) for a in range(dy+1)]) if not line else np.ones(1); BB = np.outer(bx, by).ravel()
                        tot = np.zeros(ntr)
                        for b, G in enumerate(grams[grouped]): tot += np.einsum('tij,ij->t', G, np.tensordot(BB, L[b][ci*nb:(ci+1)*nb], 1), optimize=True)
                        if line:
                            p, q = x, 1-x; rt = [p, q, p/q]
                            for vi in range(3):
                                for s in (0, 1):
                                    M = sum(K(('rest', s, e), rt[vi])*(1 if (vi < 2 or e == 0) else -1) for e in (0, 1)); tot += np.einsum('ij,ijt->t', M, W[s, vi][:I, :I])
                        else:
                            c = -1+y*y if kind == 'O' else x*y/2; dc = 2*y if kind == 'O' else x/2; q = (1+x*x-2*x*c)**-.5; p = x*q; rt = [p, q, x]
                            sides = [(1., p, q), (1., q, p), (q, p, 1.)]; dens = p*q*x*q**4*dc       # pq dp dq
                            for vi in range(3):
                                a_, b_, opp = sides[vi]; cs = (a_*a_+b_*b_-opp*opp)/(2*a_*b_); fac = dens/(a_*b_)**2 if dim == 3 else 2/np.pi*(dens/(p*q))/(a_*b_*np.sqrt(1-c*c)); ph = np.arccos(np.clip(cs, -1, 1)); ker = lambda z_: (2-2*z_)**-.5-sum(P_leg(l, z_) for l in range(LG+1))
                                for s in (0, 1):
                                    if dim == 2:      # zonal functions cos(l phi); tail = Poisson kernels, summed as series
                                        M = sum((1+(l > 0))*np.cos(l*ph)*(K(('T', s, l), rt[vi])-K(('rest', s, l % 2), rt[vi])) for l in range(LG+1))
                                        for h_ in range(nh):
                                            for e in (0, 1): l0 = LG+1 if (LG+1) % 2 == e else LG+2; M = M+sum(2*rho[h_]**(l_-l0)*np.cos(l_*ph) for l_ in range(l0, l0+500, 2))/nh*(K(('tail', s, e+2*h_), rt[vi])-K(('rest', s, e), rt[vi]))
                                        tot += fac*np.einsum('ij,ijt->t', M, W[s, vi][:I, :I])+fac*2*cs*np.einsum('ij,ijt->t', Am, W[s, vi][:m+1, :m+1]); continue
                                    M = sum((2*l+1)*P_leg(l, cs)*(K(('T', s, l), rt[vi])-K(('rest', s, l % 2), rt[vi])) for l in range(LG+1))
                                    for e in (0, 1): l0 = LG+1 if (LG+1) % 2 == e else LG+2; M = M+(2*l0+1)*.5*(ker(cs)+(1 if e == 0 else -1)*ker(-cs))*(K(('tail', s, e), rt[vi])-K(('rest', s, e), rt[vi]))
                                    tot += fac*np.einsum('ij,ijt->t', M, W[s, vi][:I, :I])+fac*3*cs*np.einsum('ij,ijt->t', Am, W[s, vi][:m+1, :m+1])
                        # subtract traces inside the group AC (not present because every term is connected), fit pair coefficients
                        cols = [pairs['AB'], pairs['BC']]+([] if grouped else [pairs['AC']]); D = np.concatenate(cols, 1); h = ntr*2//3; co = np.linalg.lstsq(D[:h], tot[:h], rcond=1e-13)[0]; worst = max(worst, np.abs(D[h:]@co-tot[h:]).max()/(1+np.abs(tot).max())); npt += 1
                        co = co.reshape(-1, Lp); PM += wt*(co[0]+co[1]/q**2+(0 if grouped else co[2]/p**2))
    print('points %d, largest relative deviation from a pair function on unseen triples: %.2e' % (npt, worst))
    zz = np.linspace(.02, 1, 25); r = np.sqrt(zz); th = np.arccos(r); h_ = [np.cos((2*i+1)*th) for i in range(nn)]
    H = sum(g[i]*r*h_[i] for i in range(m+1))-sum(PM[l-1]*ql(l, r) for l in range(1, Lp+1))-sum(beta[s][i, j]*h_[i]*h_[j]*(zz if s else 1-zz) for s in (0, 1) for i in range(I) for j in range(I))
    print('H(r)/r^2: min %.7f max %.7f  (must be kappa0 up to the fit loss)' % ((H/zz).min(), (H/zz).max()))
if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5, int(sys.argv[3]) if len(sys.argv) > 3 else 1)
