# Version 12: analytic shape coordinates (ratio r=p/q, angle C), exponential kernels, optional 4-site (disphenoid) Gram blocks on acute shapes.
import numpy as np, sys, time
from words3 import *
from sdp8 import Prob,Cls,altwords,VERT,S3,dy,gl,bern,fullword,plusword
from lp2 import zonal
from ipm3 import solve
DIM=int(([x[4:] for x in sys.argv if x.startswith('dim=')]+[3])[0]); RHO=[float(x) for x in ([x[4:] for x in sys.argv if x.startswith('rho=')]+['.7'])[0].split(',')]
CDIM=int(([x[5:] for x in sys.argv if x.startswith('cdim=')]+[0])[0])
def geo(kind,x,y,dim=None):
    global DIM
    if dim is not None:
        o_=DIM; DIM=dim; g=geo(kind,x,y); DIM=o_; return g
    if kind=='L': p=x; q=1-x; o=0*x; return dict(p=p,q=q,om=[o,o,o],kr=[2+o,2+o,2+o],pw=[p,q,p/q])
    r=x
    if kind=='O': c=-1+y*y; dc=2*y; oC=y*y
    else: c=r*y/2; dc=r/2; oC=1+c
    q=(1+r*r-2*r*c)**-.5; p=r*q; s2=1-c*c if kind!='O' else y*y*(2-y*y); cA=q*(r-c); cB=q*(1-r*c); oA=q*q*s2/(1+cA); oB=p*p*s2/(1+cB)
    if DIM>=4:
        from math import gamma as G_,pi as pi_
        S_=lambda n: 2*pi_**(n/2)/G_(n/2); Cd=2*S_(DIM-1)/S_(DIM); sn=np.sqrt(s2); f=Cd*sn**(DIM-3)*dc; return dict(p=p,q=q,om=[oA,oB,oC],kr=[f*q**(DIM+1),f*r**(DIM-1)*q**(DIM+1),f*q*q],pw=[p,q,r])    # sin^{d-2} dg = sin^{d-3} dc
    if DIM==2:
        dC=2/np.sqrt(2-y*y) if kind=='O' else r/2/np.sqrt(1-c*c); f=2/np.pi*dC; return dict(p=p,q=q,om=[oA,oB,oC],kr=[f*q**3,f*r*q**3,f*q*q],pw=[p,q,r])
    return dict(p=p,q=q,om=[oA,oB,oC],kr=[q**4*dc,r*r*q**4*dc,q*q*dc],pw=[p,q,r])
FAMS=tuple(int(z) for x in sys.argv if x.startswith('fam=') for z in x[4:].split(',')) or (0,1)
J5=int(([x[3:] for x in sys.argv if x.startswith('J5=')]+[1])[0])
class Patch:
    def __init__(s,kind,xs,ys=None,dx=3,dy=3,ng=6):
        s.kind=kind; s.xs=np.array(xs,float); s.ys=None if ys is None else np.array(ys,float); s.dx=dx; s.dy=dy if ys is not None else 0; dy=s.dy
        ch=lambda d:(1-np.cos((np.arange(d+1)+.5)*np.pi/(d+1)))/2
        px,py=ch(dx),(ch(dy) if ys is not None else np.array([0.]))
        s.Tr=np.kron(np.linalg.inv(bern(dx,px).T),np.linalg.inv(bern(dy,py).T) if dy else np.eye(1)); nb=(dx+1)*(dy+1); s.nb=nb
        g1,w1=gl(ng,0,1); BX=bern(dx,g1); BY=bern(dy,g1) if ys is not None else np.ones((1,1)); g2,w2=(g1,w1) if ys is not None else (np.array([0.]),np.array([1.]))
        s.cells=[(i,j) for i in range(len(xs)-1) for j in range(len(ys)-1 if ys is not None else 1)]; X=[];Y=[];qx=[];qy=[];qw=[];qi=[];ql=[]
        BB=np.einsum('ik,jm->ijkm',BX,BY).reshape(nb,-1)
        for ci,(i,j) in enumerate(s.cells):
            a,h=s.xs[i],s.xs[i+1]-s.xs[i]; c,k=(s.ys[j],s.ys[j+1]-s.ys[j]) if ys is not None else (0.,1.)
            X.append(np.repeat(a+h*px,dy+1)); Y.append(np.tile(c+k*py,dx+1)); qx.append(np.repeat(a+h*g1,len(g2))); qy.append(np.tile(c+k*g2,ng) if ys is not None else np.zeros(ng)); qw.append(h*k*np.repeat(w1,len(g2))*np.tile(w2,ng))
            for q in range(BB.shape[1]): qi.append(np.arange(nb)+ci*nb); ql.append(BB[:,q])
        s.X,s.Y,s.qx,s.qy,s.qw=map(np.concatenate,(X,Y,qx,qy,qw)); s.qi=np.array(qi); s.ql=np.array(ql); s.n=len(s.X); s.g=geo(kind,s.X,s.Y); gq=geo(kind,s.qx,s.qy); s.qp,s.qq=gq['p'],gq['q']
        def I(f): r=np.zeros(s.n); np.add.at(r,s.qi.ravel(),(s.ql*(s.qw*f)[:,None]).ravel()); return r
        s.I1=I(1+0*s.qp); s.Iq=I(1/s.qq**2); s.Ip=I(1/s.qp**2) if s.xs[0]>0 else None
    def coef(s,v): return (v.reshape(-1,s.nb)@s.Tr.T).ravel()
def mesh(rg=(0,.03),rI=(.03,.12,.3,.6,1),nO=3,nA=2,nOg=2,nAg=1,Lg=None,L=(.03,.08,.16,.27,.39,.5),dx=3,dyy=3,dl=3):
    ln=lambda n: dy(np.linspace(0,1,n+1),16) if np.isscalar(n) else np.array(n,float)
    rg=dy(rg,24); rI=dy(rI,24); Lg=dy([0,L[0]] if Lg is None else Lg,24); L=dy(L,24)
    return [(Patch('O',rg,ln(nOg),dx,dyy),True),(Patch('A',rg,ln(nAg),dx,dyy),True),(Patch('O',rI,ln(nO),dx,dyy),False),(Patch('A',rI,ln(nA),dx,dyy),False),(Patch('L',Lg,None,dl),True),(Patch('L',L,None,dl),False)]
V4=[str.maketrans('ABCD',t) for t in ('ABCD','BADC','CDAB','DCBA')]
_c4={}
def can4(w):
    w=red(w)
    if w in _c4: return _c4[w]
    c=cyc(w); S=set(c)
    if len(S)<2: o=''
    elif len(S)<4: o=min((x for x in (cyc(c.translate(t)) for t in V4) if 'D' not in x),key=lambda x:(len(x),x))
    else: o=min(cyc(c.translate(t)) for t in V4)
    _c4[w]=o; return o
def tr4(p,cl4=None):
    d=defaultdict(int)
    for k,v in p.items():
        if cl4 and (set(cyc(k))<=set('AC') or set(cyc(k))<=set('BD')): continue
        c=can4(k)
        if c: d[c]+=v
    return {k:v for k,v in d.items() if v}
def words_class(m,I,Lw,grouped,extra,Lw4=0,extra4=None):
    clusters=['AC','B'] if grouped else None; blocks=[]; idx={}; ents=[]
    def gi(c):
        if c not in idx: idx[c]=len(idx)
        return idx[c]
    def addblock(a,s,b,t,B,tr):
        if a==b and s!=t: B=[u for u in B if u!={'':1}]
        if not B: return
        E=[]
        for i,u in enumerate(B):
            for j,v in enumerate(B[:i+1]):
                q=tr(mul(mul(mul(D2(a,s),u),D2(b,t)),adj(v))); E.append((i,j,[(gi(c),float(x)) for c,x in q.items()]))
        blocks.append((a,s,b,t,B)); ents.append(E)
    tr3=lambda p:{c:x for c,x in trw(p).items() if not (grouped and set(c)<=set('AC'))}
    for a,b in (('A','A'),('A','B'),('A','C'),('B','B'),('B','C'),('C','C')):
        for s,t in ((1,1),(1,-1),(-1,1),(-1,-1)):
            if a==b and (s,t)==(-1,1): continue
            addblock(a,s,b,t,block_basis(a,s,b,t,Lw,cands=words(S3,Lw)+[w for w in (extra or []) if len(w)>Lw],clusters=clusters),tr3)
    if Lw4:
        for a,b in (('A','A'),('A','B'),('A','C'),('A','D')):
            for s,t in ((1,1),(1,-1),(-1,-1)):
                addblock(a,s,b,t,block_basis(a,s,b,t,Lw4,letters='ABCD',cands=words('ABCD',Lw4)+[w for w in (extra4 or []) if len(w)>Lw4],clusters=['AC','BD'] if grouped else None),lambda p: tr4(p,grouped))
    ngr=len(idx); n=max(I,m+1); W={}
    for vi,(v,big,sm) in enumerate(VERT):
        for i in range(n):
            for j in range(n):
                if (i>=I or j>=I) and (i>m or j>m): continue
                f,d=fullword(v,big,sm,i,j); g,dg=plusword(v,big,sm,i,j)
                W[(2,vi,i,j)]={gi(k):4*c/d for k,c in f.items() if not (grouped and set(k)<=set('AC'))}; W[(1,vi,i,j)]={gi(k):4*c/dg for k,c in g.items() if not (grouped and set(k)<=set('AC'))}
                if 4 in FAMS:
                    p=mul(mul(mul(P2(v),{red((big+v)*i):1}),mul(mul(P2(big),P2(sm)),mul(P2(big),P2(sm)))),{red((v+sm)*j):1}); W[(4,vi,i,j)]={gi(k):4*c/32 for k,c in trw(p).items() if not (grouped and set(k)<=set('AC'))}
                if 3 in FAMS:
                    fk=lambda x,k: mul(mul(mul(P2(x),{red((v+x)*k):1}),P2(v)),P2(x)); p=mul(mul(Pm2(v),fk(big,i)),mul(Pm2(v),fk(sm,j))); W[(3,vi,i,j)]={gi(k):4*c/256 for k,c in trw(p).items() if not (grouped and set(k)<=set('AC'))}
    if 5 in FAMS:
        ins=lambda p,q: mul(p,q)
        for vi,(v,big,sm) in enumerate(VERT):
            for x in range(2*J5):
                for y in range(2*J5):
                    (ti,i),(tj,j)=divmod(x,J5),divmod(y,J5); p=mul(P2(v),{red((big+v)*i):1}); den=1.
                    if (ti,tj)==(1,1): p=mul(p,mul(mul(P2(big),P2(sm)),mul(P2(big),P2(sm)))); den=32.
                    else:
                        pre=P2(v)
                        if ti==1 and tj==0: p=mul(mul(P2(v),mul(P2(big),P2(v))),{red((big+v)*i):1})     # factor |F_k|^2 on the big side
                        p=mul(p,mul(P2(big),P2(sm))); den=8.*(4 if ti!=tj else 1)
                    p=mul(p,{red((v+sm)*j):1})
                    if (ti,tj)==(0,1): p=mul(p,mul(P2(v),P2(sm)))      # factor |F_l|^2 on the small side (cyclically followed by P_v)
                    W[(5,vi,x,y)]={gi(k):4*c/den for k,c in trw(p).items() if not (grouped and set(k)<=set('AC'))}
    names=[None]*len(idx)
    for k,i in idx.items(): names[i]=k
    miss=[names[i] for i in range(ngr,len(idx)) if len(set(names[i]))==3]
    if miss: print('WARNING uncovered words',miss[:5])
    return blocks,ents,names,W
def build(m,I,Lw,patches,LG,als,extra=None,Lw4=0,extra4=None):
    pr=Prob(); pr.dim=DIM; pr.cdim=CDIM or DIM; pr.rho=RHO; pr.fams=FAMS; pr.fsz={5:2*J5}; pr.m=m; pr.I=I; pr.LG=LG; pr.als=als=[float(a) for a in als]; pr.patches=patches; na=len(als)
    keyof=lambda P,g: (bool(g),bool(Lw4) and P.kind=='A'); ks=[k for k in ((False,False),(True,False),(False,True),(True,True)) if any(keyof(P,g)==k for P,g in patches)]
    info=[words_class(m,I,Lw,k[0],extra,Lw4 if k[1] else 0,extra4) for k in ks]
    Lp=max(len(k)//2 for inf in info for k in inf[2] if len(set(k))==2); Lp=max(Lp,m+1,2*I); pr.Lp=Lp; cl=[]
    for key_,(blocks,ents,names,W) in zip(ks,info):
        c=Cls(); c.grouped,c.four=key_; c.names=names; c.blocks=blocks; c.patches=[P for P,g in patches if keyof(P,g)==key_]
        sides=['AB','BC'] if c.grouped else ['AB','BC','AC']; c.sides=sides
        tri=[i for i,k in enumerate(names) if len(set(k))>=3]; c.tri=tri; c.W3=len(tri); ext={i:q for q,i in enumerate(tri)}
        for i,k in enumerate(names):
            if len(set(k))==2: ext[i]=c.W3+sides.index(''.join(sorted(set(k))))*Lp+len(k)//2-1
        c.ext=ext; We=c.W3+len(sides)*Lp; c.We=We; c.nT=sum(P.n for P in c.patches); c.F=[]
        for (a,s,b,t,B),E in zip(blocks,ents):
            nb=len(B); F=np.zeros((We,nb,nb))
            for i,j,q in E:
                for w,x in q:
                    F[ext[w],i,j]+=x
                    if i!=j: F[ext[w],j,i]+=x
            c.F.append(F)
        c.Ipair=np.concatenate([np.stack([P.I1,P.Iq]+([] if c.grouped else [P.Ip]),1) for P in c.patches]); c.I1=np.concatenate([P.I1 for P in c.patches]); c.CV={}
        for key,q in W.items():
            v=np.zeros(We)
            for i,x in q.items(): v[ext[i]]+=x
            c.CV[key]=v
        for key in list(c.CV):
            if key[0]==2: c.CV[(0,)+key[1:]]=c.CV[key]-c.CV[(1,)+key[1:]]
        cat=lambda f: np.concatenate([f(P) for P in c.patches]); c.isl=cat(lambda P:np.full(P.n,P.kind=='L')); c.om=[cat(lambda P:P.g['om'][v]) for v in range(3)]; c.kr=[cat(lambda P:P.g['kr'][v]) for v in range(3)]; c.pw=[cat(lambda P:P.g['pw'][v]) for v in range(3)]
        c.krc=[cat(lambda P:geo(P.kind,P.X,P.Y,CDIM)['kr'][v]) for v in range(3)] if CDIM else c.kr
        def tocoef(v,c=c):
            o_=0;r_=[]
            for P in c.patches: r_.append(P.coef(v[o_:o_+P.n])); o_+=P.n
            return np.concatenate(r_)
        c.tocoef=tocoef; c.scale=1/c.Ipair.max(1); c.pf=c.Ipair*c.scale[:,None]; cl.append(c)
    import sdp11; return sdp11.globalpart(pr,cl,m,I,LG,als,na,Lp)
from sdp11 import save_cert as _save
def save_cert(pr,o,fn,Lw,extra,Lw4,extra4): _save(pr,o,fn,Lw,extra,more=dict(**(dict(dim=2,rho=np.array(RHO)) if DIM==2 else {}),Lw4=Lw4,extra4=np.array(extra4 or [],dtype='U20')))
def alt4(L,k0): return [((x+y)*L)[:k] for x in 'ABCD' for y in 'ABCD' if x!=y for k in range(k0,L+1)]
if __name__=='__main__':
    a=sys.argv; m,I,Lw,alt=map(int,a[1:5]); LG=int(a[5]); als=eval('['+a[6]+']'); mm=eval('dict('+a[7]+')'); Lw4,al4=map(int,a[8].split(',')); t0=time.time(); ex=altwords(alt) if alt>Lw else None; ex4=alt4(al4,Lw4+1) if al4>Lw4 else None
    pr=build(m,I,Lw,mesh(**mm),LG,als,extra=ex,Lw4=Lw4,extra4=ex4)
    print('nodes',[c.nT for c in pr.classes],'W3',[c.W3 for c in pr.classes],'We',[c.We for c in pr.classes],'blk',[max(f.shape[1] for f in c.F) for c in pr.classes],'Lp',pr.Lp,'Rt',pr.Rt,'nz',pr.nz,'build %.0fs'%(time.time()-t0),flush=True)
    if 'chk' in a:
        from sdp12chk import check
        for f,z in ((lambda k:np.exp(-k*k/2),9.),(lambda k:1/(1+k*k)**2,25.)): check(pr,f,z)
    if 'nos' in a: sys.exit()
    ck=[x[3:] for x in a if x.startswith('ck=')]; tm=float(([x[5:] for x in a if x.startswith('tmax=')]+['1e9'])[0]); st=None
    import os
    if ck and os.path.exists(ck[0]):
        Q=np.load(ck[0]); n=int(Q['n']); st=(Q['y'],[Q['S%d'%i] for i in range(n)],[Q['X%d'%i] for i in range(n)]); print('resumed',ck[0])
    o=solve(pr.classes,pr.Lp,pr.blocks,pr.Ed,pr.tail,log='v' if 'v' in a else 'log' in a,state=st,tmax=tm-(time.time()-t0))
    if ck:
        np.savez(ck[0]+'.tmp.npz',n=len(o['S']),y=o['y'],**{'S%d'%i:x for i,x in enumerate(o['S'])},**{'X%d'%i:x for i,x in enumerate(o['X'])}); os.replace(ck[0]+'.tmp.npz',ck[0])
    if ck and o['gap']>1e-3: print('not converged, checkpoint written: gap %.1e'%o['gap'],flush=True); sys.exit(3)
    fn=[x for x in a if x.endswith('.npz') and not x.startswith('ck=')]
    if fn: save_cert(pr,o,fn[0],Lw,ex,Lw4,ex4)
    print(' '.join(a[1:]),'R_X = %.5f (dual %.5f) gap %.1e dinf %.1e it %d %.0fs'%(.5/o['prim'],.5/o['dual'],o['gap'],o['dinf'],o['iters'],time.time()-t0),flush=True)
