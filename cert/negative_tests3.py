"""Named controls: every altered certificate must be rejected (exception, or certified constant worse than claimed).
usage: negative_tests3.py cert.npz claimed_RX [nsub] [first:last]     (environment SECOND=1: test second/second_verifier.py)"""
import sys, os, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, verify_x3 as verify_x
if os.environ.get('SECOND'):
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, 'second')); import second_verifier
    class verify_x: main = staticmethod(lambda path, ns, verbose: .5 / second_verifier.main(path, os.path.join(here, 'second', 'bases.json'), ns))
path, claim = sys.argv[1], float(sys.argv[2]); NS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
Z0 = np.load(path); Z0 = {k: Z0[k] for k in Z0.files}; I = int(Z0['ints'][1]); tmp = path + ('.neg2.npz' if os.environ.get('SECOND') else '.neg.npz')
gI = next(i for i in range(int(Z0['npatch'])) if str(Z0['kind_%d' % i]) == 'O' and not bool(Z0['grouped_%d' % i]))
def alter(f):
    Z = dict(Z0); f(Z); np.savez(tmp, **Z)
    try:
        with contextlib.redirect_stdout(io.StringIO()): r = verify_x.main(tmp, NS, False)
        return 'accepted' if 0 < r <= claim * (1 + 1e-9) else 'rejected: certified constant %s' % (('%.5f' % r) if r > 0 else 'none (kappa<0)')
    except (AssertionError, np.linalg.LinAlgError, ValueError, KeyError, IndexError) as e: return 'rejected: %s %s' % (type(e).__name__, str(e)[:60])
def t_none(Z): pass
def t_entry(Z): X = Z['L_%d_3' % gI].copy(); X[:, 0, 0] *= 1.001; Z['L_%d_3' % gI] = X   # one diagonal entry, 0.1 percent
def t_indef(Z): X = Z['L_%d_0' % gI].copy(); X[3, 0, 0] = -abs(X[3, 0, 0]); Z['L_%d_0' % gI] = X
def t_kernel_sign(Z): Z['G_T_0_1'] = -Z['G_T_0_1']
def t_kernel_scale(Z): Z['G_rest_0_0'] = 1.001 * Z['G_rest_0_0']
def t_patch(Z): 
    n = int(Z['npatch']) - 1; Z['npatch'] = np.array(n)
def t_gap(Z): x = Z['xs_%d' % gI].copy(); x[0] *= 1.001; Z['xs_%d' % gI] = x
def t_field(Z): G = Z['G_cost'].copy(); G[0, 1:] *= 1.01; G[1:, 0] *= 1.01; Z['G_cost'] = G
def t_schur(Z): G = Z['G_cost'].copy(); G[1, 1] *= .99; Z['G_cost'] = G
def t_orient(Z):   # exchange the index i of the longer side with j of the shorter side in one exponential block
    X = Z['G_rest_1_1'].copy(); n = X.shape[0] // I; Y = X.reshape(n, I, n, I).copy()
    for a in range(1, n): Y[0, :, a, :] = Y[0, :, a, :].T; Y[a, :, 0, :] = Y[a, :, 0, :].T
    Z['G_rest_1_1'] = Y.reshape(n * I, n * I)
def t_exponent(Z): a = Z['als'].copy(); a[-1] += 1; Z['als'] = a
def t_basis(Z): L = Z['Li'].copy(); L[1, 0] *= 1.02; Z['Li'] = L
def t_const(Z): Z['G_cT_0_3'] = 1.01 * Z['G_cT_0_3']
def t_beta(Z): X = Z['G_T_0_1'].copy(); X[0, 0] *= 1.05; Z['G_T_0_1'] = X
def t_zero(Z):
    for k in list(Z):
        if k.startswith('L_%d_' % gI): Z[k] = 0 * Z[k]
def t_angle(Z):   # one second-coordinate mesh line of the obtuse patch moved
    y = Z['ys_%d' % gI].copy(); y[1] *= 1.01; Z['ys_%d' % gI] = y
def t_swap(Z): Z['kind_%d' % gI] = np.array('A')
def t_rho(Z): r = Z['rho'].copy(); r[0] *= 1.01; Z['rho'] = r      # d=2 only
def t_dim(Z): del Z['dim']                                        # d=2 certificate read as d=3
T = [t_none, t_entry, t_indef, t_kernel_sign, t_kernel_scale, t_patch, t_gap, t_field, t_schur, t_orient, t_exponent, t_basis, t_const, t_beta, t_zero, t_angle, t_swap] + ([t_rho, t_dim] if 'dim' in Z0 else [])
if len(sys.argv) > 4: a_, b_ = map(int, sys.argv[4].split(':')); T = T[a_:b_]      # part of the list
bad = 0
for f in T:
    r = alter(f); ok = (r == 'accepted') == (f is t_none); bad += not ok; print('%-16s %-70s %s' % (f.__name__[2:], r, 'as expected' if ok else '*** UNEXPECTED'), flush=True)
os.remove(tmp); print('all controls as expected' if not bad else '%d UNEXPECTED' % bad); sys.exit(bool(bad))
