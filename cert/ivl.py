"""Small outward-rounded interval arithmetic on python decimals (precision 50).  ln, exp, sqrt of the decimal
module are correctly rounded; results are widened by one unit in the last place."""
from decimal import Decimal as D, getcontext, Context, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN
from fractions import Fraction as Fr
PREC = 50
LO = Context(prec=PREC, rounding=ROUND_FLOOR, Emin=-10**6, Emax=10**6)
HI = Context(prec=PREC, rounding=ROUND_CEILING, Emin=-10**6, Emax=10**6)

def _dn(x): return LO.next_minus(x)
def _up(x): return HI.next_plus(x)

class I:
    __slots__ = ('lo', 'hi')
    def __init__(s, lo, hi=None):
        if isinstance(lo, I): s.lo, s.hi = lo.lo, lo.hi; return
        if hi is None: hi = lo
        s.lo = s._c(lo, LO); s.hi = s._c(hi, HI); assert s.lo <= s.hi
    @staticmethod
    def _c(x, c):
        if isinstance(x, D): return c.plus(x)
        if isinstance(x, float): x = Fr(x)
        x = Fr(x); return c.divide(D(x.numerator), D(x.denominator)) if abs(x.numerator) < 10**45 and abs(x.denominator) < 10**45 else c.divide(c.create_decimal(x.numerator), (HI if (c is LO) == (x > 0) else LO).create_decimal(x.denominator))
    def __add__(s, o): o = I(o); return I(LO.add(s.lo, o.lo), HI.add(s.hi, o.hi))
    __radd__ = __add__
    def __neg__(s): return I(-s.hi, -s.lo)
    def __sub__(s, o): return s + (-I(o))
    def __rsub__(s, o): return I(o) + (-s)
    def __mul__(s, o):
        o = I(o); P = [(a, b) for a in (s.lo, s.hi) for b in (o.lo, o.hi)]
        return I(min(LO.multiply(a, b) for a, b in P), max(HI.multiply(a, b) for a, b in P))
    __rmul__ = __mul__
    def inv(s): assert s.lo > 0 or s.hi < 0; return I(LO.divide(D(1), s.hi), HI.divide(D(1), s.lo))
    def __truediv__(s, o): return s * I(o).inv()
    def __rtruediv__(s, o): return I(o) * s.inv()
    def sqrt(s): assert s.lo >= 0; return I(max(D(0), _dn(LO.sqrt(s.lo))), _up(HI.sqrt(s.hi)))
    def ln(s): assert s.lo > 0; return I(_dn(LO.ln(s.lo)), _up(HI.ln(s.hi)))
    def exp(s): return I(max(D(0), _dn(LO.exp(s.lo))), _up(HI.exp(s.hi)))
    def __pow__(s, e):
        if isinstance(e, int) and e >= 0:
            r = I(1)
            for _ in range(e): r = r * s
            if e % 2 == 0 and s.lo <= 0 <= s.hi: r = I(0, max(r.hi, D(0)))
            return r
        if s.lo == 0: assert Fr(e) > 0; return I(0, (I(s.hi).ln() * I(Fr(e))).exp().hi) if s.hi > 0 else I(0)
        return (s.ln() * I(Fr(e))).exp()
    def __lt__(s, o): return s.hi < I(o).lo
    def __gt__(s, o): return s.lo > I(o).hi
    def __le__(s, o): return s.hi <= I(o).lo
    def __ge__(s, o): return s.lo >= I(o).hi
    def __float__(s): return float((s.lo + s.hi) / 2)
    def __repr__(s): return '[%s, %s]' % (str(s.lo)[:18], str(s.hi)[:18])

def pi():
    """Machin: pi = 16 atan(1/5) - 4 atan(1/239), alternating series with exact fractions"""
    def at(n):
        s = Fr(0); k = 0; t = Fr(1, n)
        lo = hi = None
        while True:
            term = Fr(1, (2 * k + 1) * n ** (2 * k + 1))
            if k % 2 == 0: hi = s + term; s = hi
            else: lo = s - term; s = lo
            if term < Fr(1, 10**55) and lo is not None: return lo, hi
            k += 1
    a, b = at(5); c, d = at(239); return I(16 * a - 4 * d, 16 * b - 4 * c)
PI = pi()
