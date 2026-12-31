# Word machinery for three (or more) reflections R=1-2P at sites. Polynomials: dict word->coef.
from collections import defaultdict
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import product
def red(s):
    o=[]
    for c in s:
        if o and o[-1]==c: o.pop()
        else: o.append(c)
    return ''.join(o)
@lru_cache(None)
def cyc(s):
    w=red(s)
    while len(w)>=2 and w[0]==w[-1]: w=w[1:-1]
    if len(w)<=1: return ''
    return min(u[i:]+u[:i] for u in (w,w[::-1]) for i in range(len(u)))
def mul(p,q):
    d=defaultdict(int)
    for a,x in p.items():
        for b,y in q.items(): d[red(a+b)]+=x*y
    return {k:v for k,v in d.items() if v}
def add(p,q,c=1):
    d=defaultdict(int,p)
    for k,v in q.items(): d[k]+=c*v
    return {k:v for k,v in d.items() if v}
def adj(p): return {k[::-1]:v for k,v in p.items()}
def P2(a): return {'':1,a:-1}       # 2P_a
def Pm2(a): return {'':1,a:1}       # 2(1-P_a)
def D2(a,s): return P2(a) if s>0 else Pm2(a)
def trw(p):  # real trace -> cyclic classes (coefficient of N(w); tr = 4*sum)
    d=defaultdict(int)
    for k,v in p.items():
        c=cyc(k)
        if c: d[c]+=v
    return {k:v for k,v in d.items() if v}
def special(p,S):  # all letters outside S -> identity
    d=defaultdict(int)
    for k,v in p.items(): d[red(''.join(c for c in k if c in S))]+=v
    return {k:v for k,v in d.items() if v}
def words(letters,L):
    out=['']; cur=['']
    for _ in range(L):
        cur=[w+c for w in cur for c in letters if not w or w[-1]!=c]; out+=cur
    return out
def block_basis(a,s,b,t,L,letters='ABC',cands=None,clusters=None):
    """integer combinations U of words with D_a^s U D_b^t vanishing on all one-letter specialisations; independent."""
    W=[w for w in (cands if cands is not None else words(letters,L)) if not w or (w[0]!=a and w[-1]!=b)]
    clusters=['']+(list(letters) if clusters is None else list(clusters))
    # specialisation vector of D_a^s w D_b^t
    rows=[]
    keys={}
    for w in W:
        v={}
        for S in clusters:
            q=special(mul(mul(D2(a,s),{w:1}),D2(b,t)),S)
            for k,c in q.items(): v[(S,k)]=v.get((S,k),0)+c
        rows.append({k:Fr(c) for k,c in v.items() if c})
    # elimination: process words by length; express specialisation by pivots
    piv=[]; basis=[]
    for w,r in zip(W,rows):
        r=dict(r); comb={w:Fr(1)}
        for k,pr,pc in piv:
            if r.get(k,0)!=0:
                f=r[k]/pr[k]
                for kk,c in pr.items(): r[kk]=r.get(kk,0)-f*c
                for kk,c in pc.items(): comb[kk]=comb.get(kk,0)-f*c
        r={k:c for k,c in r.items() if c!=0}
        if r: k=min(r); piv.append((k,r,comb))
        else: basis.append({k:c for k,c in comb.items() if c!=0})
    return basis
