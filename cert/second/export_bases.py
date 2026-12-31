"""Writes the Gram bases (polynomials in the reflections) as data for second_verifier.py."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from algebra import word_data
Z = np.load(sys.argv[1]); m, I, Lw, LG = [int(v) for v in Z['ints']]; ex = tuple(str(w) for w in Z['extra']); o = {}
for gr in (False, True):
    o[str(gr)] = [[a, s, b, t, [{w: [c.numerator, c.denominator] for w, c in u.items()} for u in B]] for a, s, b, t, B in word_data(m, I, Lw, gr, ex).blocks]
json.dump(o, open(sys.argv[2], 'w'))
