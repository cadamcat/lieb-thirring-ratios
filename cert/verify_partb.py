"""R_{1,d}, 3 <= d <= 20, from the exchange constant R_X, following section 7 of the paper (self-contained: no outside data).
 (1) Fourier minorant cert/nash_own.json -> r_N ;  (2) R <= r_N R_X (1-u/(9(d-2)))^((d-2)/2)
 (2'),(3') the same with a magnetic field: (2) holds as it is, and (3) with B=0 (Proposition 'mag')
 (3) R <= G(u) = prod_j (1+C_j u)^(1/2) (Y-D0)^(-d/2) with c2 = d0+24-12 sqrt3 (Lemma cubic).
 (2) decreases and (3) increases in u, so it is enough to compare both with the target at one point u*.
usage: verify_partb.py R_X [badnash|badparam]     parameters: cert/partb_params.json (d: d0, B, d^2 v, u*, target).
 controls (must fail): badnash raises one weight of the minorant by 0.1%, badparam replaces the constant c2 by d0+24 (same parameters)"""
import sys, os, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from ivl import I, PI
from verify_branch2 import check_nash
from verify_highd import second, gamma_ratio
CC = 24 - 12 * I(3).sqrt()
MAG = {3: ('0.05978', '1.10860'), 4: ('0.01312', '1.11148')}      # d: u*, target ; arbitrary magnetic field, no added population (B=0)
def second_mag(d, rN, u):
    C = [(1 + Fr(3, 4) ** j / (3 * d)) ** 2 * (Fr(8, 9) if j == d - 1 else 1) - 1 for j in range(d)]; assert all(c > -1 for c in C) and sum(c / (1 + c * u) for c in C) > 0
    p = Fr(1)
    for c in C: p *= 1 + c * u
    return I(p).sqrt() * rN * PI.sqrt() / (2 * I(3).sqrt()) * I(d + 3) ** Fr(d + 3, 2) / I(d + 2) ** Fr(d + 2, 2) * gamma_ratio(d)     # q_0^(-d/2) prod (1+C_j u)^(1/2)
if __name__ == '__main__':
    t0 = time.time(); RX = Fr(sys.argv[1]); path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nash_own.json')
    if 'badnash' in sys.argv:
        dd = json.load(open(path)); dd['atoms'][3][1] += dd['atoms'][3][1] // 1000; path = os.path.join(os.path.dirname(path), 'nash_bad.json'); json.dump(dd, open(path, 'w'))
    rN = check_nash(path); print('r_N <=', float(rN.hi)); out = []
    PR = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'partb_params.json')))
    if 'badparam' in sys.argv: CC = I(24)
    for d in range(3, 21):
        d0, B, v, u, target = map(Fr, PR[str(d)]); v = v / (d * d); assert 0 < d0 and 0 < B and 0 < v and 0 < u < 1
        R1 = I(RX) * rN * I(1 - u / (9 * (d - 2))) ** Fr(d - 2, 2); R2 = second(d, rN, CC + d0, d0, B, v, u)
        assert R1 < target and R2 < target, 'target not reached for d=%d' % d
        out.append((d, target)); print('d=%2d  R_{1,d} <= %.5f   d0=%s B=%s d^2 v=%s u*=%s   (%.7f, %.7f)' % (d, float(target), d0, B, v * d * d, u, float(R1.hi), float(R2.hi)), flush=True)
    for d, (u, target) in MAG.items():
        u, target = Fr(u), Fr(target); R1 = I(RX) * rN * I(1 - u / (9 * (d - 2))) ** Fr(d - 2, 2); R2 = second_mag(d, rN, u); assert R1 < target and R2 < target, 'magnetic target not reached for d=%d' % d
        print('d=%2d  any magnetic field, scalar V: ratio <= %.5f   u*=%s   (%.7f, %.7f)' % (d, float(target), u, float(R1.hi), float(R2.hi)))
    print('CERTIFIED (given R_X):', ', '.join('%d: %.5f' % (d, float(t)) for d, t in out), ' %.0fs' % (time.time() - t0))
