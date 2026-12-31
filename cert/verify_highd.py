"""R_{1,d} for d >= 4 from the exchange constant R_X (own code, interval arithmetic cert/ivl.py).
 First branch:  R <= r_N R_X (1-u/(9(d-2)))^((d-2)/2).
 Second branch: R <= prod_j (1+C_j u)^(1/2) / K^(d/2), log-normal law of variance v (Abdulsater, sections 3-6, formulas re-derived).
usage: verify_highd.py DATA_DIR R_X   (parameters are found by a float search and then checked with intervals)"""
import sys, os, json, time, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from math import factorial
from ivl import I, PI
from verify_branch2 import check_cubic, check_nash

def erfc(x):
    """1 - 2/sqrt(pi) sum (-1)^k x^(2k+1)/(k!(2k+1)), x interval in [0,2]; alternating tail"""
    s = I(0); t = x; k = 0
    while True:
        term = t / (2 * k + 1); s = s + (term if k % 2 == 0 else -term)
        if k > 8 and term < Fr(1, 10**40): break
        k += 1; t = t * x * x / k
    return 1 - 2 / PI.sqrt() * (s + I(-Fr(1, 10**40), Fr(1, 10**40)))
def gamma_ratio(d):   # Gamma((d+4)/2)/Gamma((d+5)/2)
    def g(n):         # Gamma(n/2) = (rational, power of sqrt(pi))
        if n % 2 == 0: return Fr(factorial(n // 2 - 1)), 0
        r = Fr(1); m = Fr(n, 2)
        while m > 1: m -= 1; r *= m
        return r, 1
    (a, p), (b, q) = g(d + 4), g(d + 5); return I(a / b) * PI.sqrt() ** (p - q) if p >= q else I(a / b) / PI.sqrt()
def second(d, rN, c2, d0, B, v, u):
    Rs = rN * PI.sqrt() / (2 * I(3).sqrt()) * I(d + 3) ** Fr(d + 3, 2) / I(d + 2) ** Fr(d + 2, 2) * gamma_ratio(d)     # q_0^(-d/2)
    q0 = Rs ** Fr(-2, d)
    D0 = d0 * I((d + 2) * v).exp() * I(B / d0) ** Fr(d + 2, d); J0 = 1 + 1 / (d * d * v); th = I(v / 9).exp() * erfc(d * I(v).sqrt() / 2)
    M = 1 + 3 * B + c2 * th * d0 * B; Y = q0 * I(1 + B) ** Fr(d + 3, d) * M ** Fr(-1, d); K = Y - D0; assert K > 0
    C = []
    for j in range(d):
        x = (1 + Fr(3, 4) ** j / (3 * d)) ** 2 * (Fr(8, 9) if j == d - 1 else 1) - 1; C.append(x * (1 + B) + J0 * B)
    assert all(1 + c * u > 0 and 1 + c > 0 for c in C) and sum(c / (1 + c * u) for c in C) > 0     # increasing on [0,u]
    p = Fr(1)
    for c in C: p *= 1 + c * u
    return I(p).sqrt() / K ** Fr(d, 2)
if __name__ == '__main__':
    t0 = time.time(); dd = sys.argv[1]; RX = Fr(sys.argv[2]); cub = {}
    for x in json.load(open(dd + '/cubic_nogap.json')):
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f: json.dump(x, f)
        al, d0, c = check_cubic(f.name); os.unlink(f.name); assert al == 1; cub[d0] = c
    rN = check_nash(dd + '/nash.json'); print('r_N in', rN, '%.0fs' % (time.time() - t0), flush=True)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work'))
    from highd import best
    out = []
    for d in range(3, 21):
        val, d0, B, vd2, u, _ = best(d, float(RX)); d0 = Fr(str(d0)); B = Fr(round(B * 10**5), 10**5); v = Fr(round(vd2 * 1000), 1000 * d * d); u = Fr(round(u * 10**6), 10**6)
        target = Fr(int(val * 10**5) + 1, 10**5)
        for _ in range(3):
            R1 = I(RX) * rN * I(1 - u / (9 * (d - 2))) ** Fr(d - 2, 2); R2 = second(d, rN, cub[d0], d0, B, v, u)
            if R1 < target and R2 < target: break
            target += Fr(1, 10**5)
        assert R1 < target and R2 < target; out.append((d, target))
        print('d=%2d  R_{1,d} <= %.5f   d0=%s B=%s v=%s u*=%s   branches %s %s' % (d, float(target), d0, B, v, u, R1, R2), flush=True)
    top = I(RX) * rN; print('every d >= 3: R_{1,d} <= r_N R_X in', top)
    print('CERTIFIED (given R_X):', ', '.join('%d: %.5f' % (d, float(t)) for d, t in out))
