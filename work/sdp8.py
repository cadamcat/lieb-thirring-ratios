# Certificate-form SDP: hat-function mesh on shape space, Toeplitz scale kernels, sphere modes l<=LG + tail.
import numpy as np, sys, time
from words3 import *
from sdp3 import fullword,plusword
from lp2 import zonal
from ipm2 import solve
class Cls: pass
S3='ABC'
def gl(n,a,b): x,w=np.polynomial.legendre.leggauss(n); return a+(b-a)*(x+1)/2,w*(b-a)/2
VERT=[('A','B','C'),('B','A','C'),('C','B','A')]   # (vertex, big side end, small side end)
def altwords(L,k0=4):
    return [((x+y)*L)[:k] for x in S3 for y in S3 if x!=y for k in range(k0,L+1)]
def geo(kind,x,y):
    """kind I/0: (p,u); II: (v,s); L: p.  returns dict with p,q, 1-cA,1-cB,1+cC, t's, kappa, rho"""
    if kind in ('I','0'): p=x; q=1-p+p*y*y; e=p*y*y; rho=2*p*p*q*y
    elif kind=='II': q=.5*(1+x*x); p=.5*(1+x*x*y); e=.5*x*x*(1+y); rho=p*q*x**3/2
    else: p=x; q=1-p; e=0*p; rho=2+0*p
    with np.errstate(divide='ignore',invalid='ignore'):
        oA=e*(q+1-p)/(2*p) if kind!='0' else e/np.where(p>0,p,1)*(q+1-p)/2
        if kind in('I','0'): oA=y*y*(q+1-p)/2
        oB=e*(p+1-q)/(2*q); 
        if kind in ('I','0'): oC=y*y*(p+q+1)/(2*q)
        else: oC=e*(p+q+1)/(2*p*q)
        tA=-np.log(p); tB=-np.log(q); tC=np.log(q/p)
    # kappa*rho : careful at p=0
    if kind in ('I','0'): kr=[2*q*y, 2*p*p*y/q, 2*y/q]
    elif kind=='II': kr=[rho/p**2,rho/q**2,rho/(p*q)**2]
    else: kr=[rho,rho,rho]
    return dict(p=p,q=q,om=[oA,oB,oC],t=[tA,tB,tC],kr=kr)
from math import comb
def bern(d,x): return np.array([comb(d,i)*x**i*(1-x)**(d-i) for i in range(d+1)])
class Patch:
    """cells of a rectangular mesh, tensor Bernstein basis of degree (dx,dy) on each"""
    def __init__(s,kind,xs,ys=None,dx=3,dy=3,ng=6):
        s.kind=kind; s.xs=np.array(xs,float); s.ys=None if ys is None else np.array(ys,float); s.dx=dx; s.dy=dy if ys is not None else 0; dy=s.dy
        ch=lambda d:(1-np.cos((np.arange(d+1)+.5)*np.pi/(d+1)))/2
        px,py=ch(dx),(ch(dy) if ys is not None else np.array([0.])); s.px,s.py=px,py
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
        s.integ=I; s.I1=I(1+0*s.qp); s.Iq=I(1/s.qq**2); s.Ip=I(1/s.qp**2) if kind!='0' and not(kind=='L' and s.xs[0]==0) else None
    def coef(s,v): return (v.reshape(-1,s.nb)@s.Tr.T).ravel()
class Prob: pass
def words_class(m,I,Lw,grouped,extra):
    clusters=['AC','B'] if grouped else None
    blocks=[]; idx={}
    def gi(c):
        if c not in idx: idx[c]=len(idx)
        return idx[c]
    ents=[]
    for a,b in (('A','A'),('A','B'),('A','C'),('B','B'),('B','C'),('C','C')):
        for s,t in ((1,1),(1,-1),(-1,1),(-1,-1)):
            if a==b and (s,t)==(-1,1): continue
            B=block_basis(a,s,b,t,Lw,cands=words(S3,Lw)+[w for w in (extra or []) if len(w)>Lw],clusters=clusters)
            if a==b and s!=t: B=[u for u in B if u!={'':1}]
            if not B: continue
            E=[]
            for i,u in enumerate(B):
                for j,v in enumerate(B[:i+1]):
                    q=trw(mul(mul(mul(D2(a,s),u),D2(b,t)),adj(v)))
                    E.append((i,j,[(gi(c),float(x)) for c,x in q.items() if not (grouped and set(c)<=set('AC'))]))
            blocks.append((a,s,b,t,B)); ents.append(E)
    ngr=len(idx); n=max(I,m+1); W={}
    for vi,(v,big,sm) in enumerate(VERT):
        for i in range(n):
            for j in range(n):
                if (i>=I or j>=I) and (i>m or j>m): continue
                f,d=fullword(v,big,sm,i,j); g,dg=plusword(v,big,sm,i,j)
                F={gi(k):4*c/d for k,c in f.items() if not (grouped and set(k)<=set('AC'))}; P={gi(k):4*c/dg for k,c in g.items() if not (grouped and set(k)<=set('AC'))}
                W[(2,vi,i,j)]=F; W[(1,vi,i,j)]=P
    names=[None]*len(idx)
    for k,i in idx.items(): names[i]=k
    miss=[names[i] for i in range(ngr,len(idx)) if len(set(names[i]))==3]
    if miss: print('WARNING uncovered words',miss[:5])
    return blocks,ents,names,W
def build(m,I,Lw,patches,LG,A,delta,extra=None,ltail=True):
    """patches: list of (Patch, grouped)"""
    pr=Prob(); pr.m=m; pr.I=I; pr.LG=LG; pr.A=A; pr.delta=delta; classes=[]; pr.patches=patches
    info=[words_class(m,I,Lw,g,extra) for g in (False,True)]
    Lp=max(len(k)//2 for inf in info for k in inf[2] if len(set(k))==2)
    for i in range(m+1): Lp=max(Lp,i+1)
    Lp=max(Lp,2*I) if False else Lp
    pr.Lp=Lp; cl=[]
    for gi_,(blocks,ents,names,W) in enumerate(info):
        c=Cls(); c.grouped=bool(gi_); c.names=names; c.blocks=blocks
        c.patches=[P for P,g in patches if g==c.grouped]
        if not c.patches: cl.append(None); continue
        sides=['AB','BC'] if c.grouped else ['AB','BC','AC']; c.sides=sides
        tri=[i for i,k in enumerate(names) if len(set(k))==3]; c.tri=tri; c.W3=len(tri); ext={i:q for q,i in enumerate(tri)}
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
        c.Ipair=np.concatenate([np.stack([P.I1,P.Iq]+([] if c.grouped else [P.Ip]),1) for P in c.patches])
        c.I1=np.concatenate([P.I1 for P in c.patches])
        c.CV={}
        for key,q in W.items():
            v=np.zeros(We)
            for i,x in q.items(): v[ext[i]]+=x
            c.CV[key]=v
        for key in list(c.CV):
            if key[0]==2: c.CV[(0,)+key[1:]]=c.CV[key]-c.CV[(1,)+key[1:]]
        c.isl=np.concatenate([np.full(P.n,P.kind=='L') for P in c.patches])
        c.om=[np.concatenate([P.g['om'][v] for P in c.patches]) for v in range(3)]; c.t=[np.concatenate([P.g['t'][v] for P in c.patches]) for v in range(3)]; c.kr=[np.concatenate([P.g['kr'][v] for P in c.patches]) for v in range(3)]
        def tocoef(v,c=c):
            o_=0;r_=[]
            for P in c.patches: r_.append(P.coef(v[o_:o_+P.n])); o_+=P.n
            return np.concatenate(r_)
        c.tocoef=tocoef
        # node scaling: y stored multiplied by scale so that Gram entries O(1)
        c.scale=1/c.Ipair.max(1); c.pf=c.Ipair*c.scale[:,None]; cl.append(c)
    classes=[c for c in cl if c is not None]; pr.classes=classes
    ny=sum(c.nT*c.W3 for c in classes); N=ny+Lp+1; pr.ny=ny; pr.N=N
    # compressed rows: a Row is (dict {(ci,s,v,i,j): node coefficient array}, tail vector over (M_1..M_Lp,lam))
    nn=max(I,m+1)
    class Row:
        __slots__=('d','t')
        def __init__(s,d=None,t=None): s.d={} if d is None else d; s.t=np.zeros(Lp+1) if t is None else t
        def __add__(s,o):
            if isinstance(o,(int,float)): return s
            d=dict(s.d)
            for k,v in o.d.items(): d[k]=d[k]+v if k in d else v
            return Row(d,s.t+o.t)
        __radd__=__add__
        def __rmul__(s,x): return Row({k:x*v for k,v in s.d.items()},x*s.t)
        def __neg__(s): return -1.*s
        def __sub__(s,o): return s+(-o)
    def row(kf,sg,i,j,sy=False):
        d={}
        for ci,c in enumerate(classes):
            ker=kf(c)
            for v in range(3):
                k_=c.tocoef(ker[v])/c.scale
                if not np.any(k_): continue
                for (a_,b_,w_) in (((i,j,.5),(j,i,.5)) if sy else ((i,j,1.),)):
                    for s_ in ((0,1) if sg==2 else (sg,)):
                        key=(ci,s_,v,a_,b_); d[key]=d[key]+w_*k_ if key in d else w_*k_
        return Row(d)
    pr.row=row
    def ql(l):
        t=np.zeros(Lp+1)
        if l>0: t[l-1]=1
        return Row(None,t)
    # cos values: c_v = 1-om (A,B), -1+om (C)
    cosv=lambda c,v: (1-c.om[v]) if v<2 else (-1+c.om[v])
    G=[];Ed={}
    d=m+2; low=[(i,j) for i in range(d) for j in range(i+1)]; E=np.zeros((len(low),d,d)); ro=[]
    for q,(i,j) in enumerate(low):
        E[q,i,j]=E[q,j,i]=1
        if i==0: r=Row(); r.t[-1]=1
        elif j==0: r=.5*(ql(i-1)+ql(i))
        else: r=row(lambda c:[np.where(c.isl,0,3*cosv(c,v)*c.kr[v]) for v in range(3)],2,i-1,j-1,True)
        ro.append(r)
    Ed['cost']=E; G.append(('cost',ro))
    lowI=[(i,j) for i in range(I) for j in range(i+1)]; full=[(i,j) for i in range(I) for j in range(I)]
    dT=(A+1)*I; nR=len(lowI)+A*len(full); ET=np.zeros((nR,dT,dT)); q=0
    for i,j in lowI:
        for al in range(A+1): ET[q,al*I+i,al*I+j]=ET[q,al*I+j,al*I+i]=1
        q+=1
    for a in range(1,A+1):
        for i,j in full:
            for be in range(A+1-a): ET[q,(be+a)*I+i,be*I+j]=1; ET[q,be*I+j,(be+a)*I+i]=1
            q+=1
    Ed['T']=ET; EI=np.zeros((len(lowI),I,I))
    for q,(i,j) in enumerate(lowI): EI[q,i,j]=EI[q,j,i]=1
    Ed['I']=EI
    def B3(x):
        x=np.abs(x); return np.where(x<1,2/3-x*x+x**3/2,np.where(x<2,(2-x)**3/6,0.))
    psi=lambda a,t: B3(t/delta-a)/delta
    def toep(wf,sg):  # wf(c)-> list of 3 weight arrays (without psi)
        ro=[]; W={id(c):wf(c) for c in classes}
        for i,j in lowI: ro.append(row(lambda c:[W[id(c)][v]*psi(0,c.t[v]) for v in range(3)],sg,i,j,True))
        for a in range(1,A+1):
            for i,j in full: ro.append(row(lambda c:[.5*W[id(c)][v]*psi(a,c.t[v]) for v in range(3)],sg,i,j)+(row(lambda c:[.5*W[id(c)][v]*psi(a,-c.t[v]) for v in range(3)],sg,j,i) if a==1 else 0))
        return ro
    def tailw(e):
        l0=LG+1 if (LG+1)%2==e else LG+2; sgn=1 if e==0 else -1
        def f(c):
            o=[]
            for v in range(3):
                om=np.maximum(np.where(c.isl,1.,c.om[v]),1e-200); cc=1-om   # for C: cc=-c
                Ks=(2*om)**-.5-sum(zonal(l,3,cc) for l in range(LG+1)); Kr=(2*(2-om))**-.5-sum(zonal(l,3,-cc) for l in range(LG+1))
                g=.5*(Ks+sgn*Kr) if v<2 else .5*(Kr+sgn*Ks); o.append(np.where(c.isl,0,(2*l0+1)*g*c.kr[v]))
            return o
        return f
    def prodpoly(sg,i,j):
        co=defaultdict(float)
        for a in (i+j+1,abs(i-j)): co[a]+=.5
        r2=defaultdict(float)
        for a,c in co.items(): r2[a]+=c/2; r2[a+1]+=c/4; r2[abs(a-1)]+=c/4
        if sg==1: return r2
        o=defaultdict(float,co)
        for a,c in r2.items(): o[a]-=c
        return o
    pr.gname=['cost']
    for sg in (0,1):
        T=[toep(lambda c,l=l:[np.where(c.isl,0,(2*l+1)*zonal(l,3,cosv(c,v))*c.kr[v]) for v in range(3)],sg) for l in range(LG+1)]
        L0=toep(lambda c:[np.where(c.isl,c.kr[v],0) if v<2 else 0*c.kr[v] for v in range(3)],sg); Lp_=toep(lambda c:[np.where(c.isl,c.kr[v],0) if v==2 else 0*c.kr[v] for v in range(3)],sg)
        tot=None
        for l in range(LG+1): G.append(('T',T[l])); pr.gname.append(('T',sg,l))
        for e in (0,1):
            L=[.5*(x+(1. if e==0 else -1.)*z) for x,z in zip(L0,Lp_)]; tot=L[:len(lowI)] if tot is None else [x+z for x,z in zip(tot,L[:len(lowI)])]; rest=[L[r]-sum((T[l][r] for l in range(e,LG+1,2)),Row()) for r in range(len(L))]
            if ltail: tb=toep(tailw(e),sg); G.append(('T',tb)); pr.gname.append(('tail',sg,e)); rest=[x-z for x,z in zip(rest,tb)]
            G.append(('T',rest)); pr.gname.append(('rest',sg,e))
        ro=[]
        for i,j in lowI:
            r=Row()
            for l,c in prodpoly(sg,i,j).items():
                if l>0:
                    if l>Lp: raise ValueError('Lp too small')
                    r.t[l-1]+=2*c
            ro.append(r)
        G.append(('I',[x-z for x,z in zip(ro,tot)])); pr.gname.append(('bessel',sg))
    pr.Ed=Ed; pr.lowI=lowI; pr.full=full; pr.blocks=[]; o_=0; tl=[]
    acc=[{} for c in classes]
    for k,ro in G:
        pr.blocks.append((k,o_))
        for r in ro:
            tl.append(r.t)
            for (ci,s_,v,i,j),kk in r.d.items(): acc[ci].setdefault((s_,v,i,j),([],[])); q=acc[ci][(s_,v,i,j)]; q[0].append(o_); q[1].append(kk)
            o_+=1
    pr.tail=np.array(tl); pr.Rt=o_
    for ci,c in enumerate(classes):
        c.beta=sorted(k for k in c.CV if k[0]<2); c.CVb=np.array([c.CV[k] for k in c.beta]); c.kap=[(np.array(acc[ci][k][0],int),np.array(acc[ci][k][1])) if k in acc[ci] else (np.zeros(0,int),np.zeros((0,c.nT))) for k in c.beta]
    pr.G=[(k,None) for k,_ in G]; return pr
def state_vec(pr,Ff,zmax=9.,nz=120):
    """exact-ish moment vector of N=1 radial state with quadrature over cells"""
    x,w0=np.polynomial.legendre.leggauss(nz); z0=zmax*(x+1)/2; w1=w0*zmax/2*z0; E=np.sum(w1*Ff(z0)**2); y=np.zeros(pr.N); o=0
    for c in pr.classes:
        oo=0; Y=np.zeros((c.nT,c.W3))
        for P in c.patches:
            pp=np.maximum(P.qp,1e-3); pm=np.maximum(P.qp,1e-12); nq=len(pp)
            hi=np.where(pp<.9,zmax/np.minimum(pp,1),zmax*1.0001)
            hi=np.minimum(hi,zmax*200)
            z=np.concatenate([z0*np.ones((nq,1)),zmax+(hi-zmax)[:,None]*(x+1)/2],1); w=np.concatenate([w0*zmax/2*z0*np.ones((nq,1)),(hi-zmax)[:,None]/2*w0*(zmax+(hi-zmax)[:,None]*(x+1)/2)],1)
            a=Ff(z); cc=Ff(P.qp[:,None]*z); b=Ff(P.qq[:,None]*z); g=np.zeros(z.shape+(3,3))
            for i in range(3): g[...,i,i]=1
            g[...,0,1]=g[...,1,0]=a; g[...,0,2]=g[...,2,0]=cc; g[...,1,2]=g[...,2,1]=b; R=[]
            for i in range(3): M=np.zeros_like(g); M[...,i,:]=g[...,i,:]; R.append(np.eye(3)-2*M)
            cache={}
            def prod(wd):
                if wd not in cache: cache[wd]=R['ABC'.index(wd[0])] if len(wd)==1 else prod(wd[:-1])@R['ABC'.index(wd[-1])]
                return cache[wd]
            for q,i in enumerate(c.tri):
                wd=c.names[i]; tr=np.trace(prod(wd),axis1=-2,axis2=-1)-3
                for S in (['AC','B'] if c.grouped else 'ABC'):
                    ws=red(''.join(h for h in wd if h in S))
                    if ws: tr=tr-(np.trace(prod(ws),axis1=-2,axis2=-1)-3)
                val=np.sum(tr/4*w,1)/E*P.qw; np.add.at(Y[:,q],oo+P.qi.ravel(),(P.ql*val[:,None]).ravel())
            oo+=P.n
        y[o:o+c.nT*c.W3]=(Y*c.scale[:,None]).ravel(); o+=c.nT*c.W3
    r=np.clip(Ff(z0),-1,1)
    for l in range(1,pr.Lp+1): y[pr.ny+l-1]=np.sum(w1*.5*(np.cos(2*l*np.arccos(r))-(-1)**l))/E
    y[-1]=1.; return y
def check(pr,y):
    o=0; ml=[]
    for c in pr.classes:
        Y=np.zeros((c.nT,c.We)); Y[:,:c.W3]=y[o:o+c.nT*c.W3].reshape(c.nT,c.W3); o+=c.nT*c.W3
        for s in range(len(c.sides)): Y[:,c.W3+s*pr.Lp:c.W3+(s+1)*pr.Lp]=c.pf[:,s:s+1]*y[pr.ny:pr.ny+pr.Lp]
        ml.append(min(np.linalg.eigvalsh(np.einsum('tw,wij->tij',Y,f,optimize=True)).min() for f in c.F))
    val=pr.tail@y[pr.ny:]; o=0
    for c in pr.classes:
        Y=np.zeros((c.nT,c.We)); Y[:,:c.W3]=y[o:o+c.nT*c.W3].reshape(c.nT,c.W3); o+=c.nT*c.W3
        for s in range(len(c.sides)): Y[:,c.W3+s*pr.Lp:c.W3+(s+1)*pr.Lp]=c.pf[:,s:s+1]*y[pr.ny:pr.ny+pr.Lp]
        Zb=Y@c.CVb.T
        for b,(r,k) in enumerate(c.kap):
            if len(r): val[r]+=k@Zb[:,b]
    ev=[np.linalg.eigvalsh(np.einsum('r,rij->ij',val[o_:o_+len(pr.Ed[k])],pr.Ed[k])).min() for k,o_ in pr.blocks]
    M=np.einsum('r,rij->ij',val[:len(pr.Ed['cost'])],pr.Ed['cost']); lam=M[0,1:]@np.linalg.solve(M[1:,1:],M[0,1:])
    i=np.argsort(ev[1:])[:4]+1; print('local min',['%.1e'%v for v in ml],'global worst',[(pr.gname[k],'%.1e'%ev[k]) for k in i],'state R=%.5f'%(.5/lam))
def dy(x,b=24): return np.round(np.asarray(x)*2.**b)/2.**b
def p1_of(A,delta): return np.floor(2.**24/(1+np.exp((A+2)*delta))*(1-1e-9))/2.**24
def graded(a,b,n,pw): # n cells from a to b, graded towards a if pw>1
    return dy(a+(b-a)*(np.arange(n+1)/n)**pw,20)
def mesh(p1,A,delta,nk,nu,nz,nmu,n0u,dx,dyy,dl,last=1,lk=1,pz=1.,sub=None,pg=0.,du0=None):
    '''region I: p breakpoints exp(-k*delta/nk) (last interval before 1/2 split); line breakpoints: all knots of t_A,t_B,t_C, each split lk'''
    ln2=np.log(2.); ks=np.arange(1,int(np.ceil((A+2)*nk))+1)*delta/nk; ks=ks[(ks>ln2*1.02)&(ks<-np.log(p1)*.999)]
    pI=np.r_[p1,np.sort(np.exp(-ks)),.5]
    if last>1: pI=np.r_[pI[:-2],np.linspace(pI[-2],.5,last+1)]
    if sub is not None: pI=np.concatenate([np.linspace(pI[i],pI[i+1],sub[min(len(sub)-1,len(pI)-2-i)]+1)[:-1] for i in range(len(pI)-1)]+[[.5]])
    kk=np.arange(1,A+3)*delta; L=np.r_[np.exp(-kk),1-np.exp(-kk),1/(1+np.exp(kk))]; L=np.sort(L[(L>p1*1.01)&(L<.499)]); L=np.r_[p1,L[np.r_[True,np.diff(L)>1e-3*L[1:]]],.5]
    L=np.concatenate([np.linspace(L[i],L[i+1],lk+1)[:-1] for i in range(len(L)-1)]+[[.5]])
    pI=np.r_[p1,dy(pI[1:-1]),.5]; L=np.r_[p1,dy(L[1:-1]),.5]; lin=lambda n: dy(np.linspace(0,1,n+1),16)
    p0=np.array([0,p1])
    out=[]
    for kind,g,ys,d in (('I',pI,lin(nu),(dx,dyy)),('L',L,None,(dl,0))):
        k=int(np.searchsorted(g,pg)) if pg>0 else 0; k=min(k,len(g)-2)
        if k>0 and g[k]>p1: out.append((Patch(kind,g[:k+1],ys if ys is None else lin(n0u),d[0],d[1]),True)); out.append((Patch(kind,g[k:],ys,d[0],d[1]),False))
        else: out.append((Patch(kind,g,ys,d[0],d[1]),False))
    return out+[(Patch('II',graded(0,1,nz,pz),lin(nmu),dx,dyy),False),(Patch('0',p0,lin(n0u),1,dyy),True),(Patch('L',p0,None,1),True)]
def save_cert(pr,o,fn,Lw,extra,shift=2e-14):
    sym=lambda x:.5*(x+np.swapaxes(x,-1,-2)); sh=lambda x: sym(x)+shift*np.trace(x,axis1=-2,axis2=-1)[...,None,None]*np.eye(x.shape[-1])
    D=dict(ints=np.array([pr.m,pr.I,Lw,pr.LG,pr.A]),delta=pr.delta,extra=np.array(extra or [],dtype='U20'),npatch=len(pr.patches)); X=o['X']; q=0; per={}
    for c in pr.classes:
        for b in range(len(c.F)):
            x=sh(X[q]*c.scale[:,None,None]); q+=1; oo=0
            for P in c.patches: per[(id(P),b)]=x[oo:oo+P.n]; oo+=P.n
    for i,(P,g) in enumerate(pr.patches):
        D['kind_%d'%i]=P.kind; D['grouped_%d'%i]=g; D['xs_%d'%i]=P.xs; D['deg_%d'%i]=np.array([P.dx,P.dy])
        if P.ys is not None: D['ys_%d'%i]=P.ys
        for (pid,b),x in per.items():
            if pid==id(P): D['L_%d_%d'%(i,b)]=x
    keys=o['keys']; pos={k:[j for j,(kk,_) in enumerate(pr.G) if kk==k] for k in keys}
    for qi,k in enumerate(keys):
        for r,j in enumerate(pos[k]):
            nm=pr.gname[j]; nm=nm if isinstance(nm,str) else '_'.join(str(z) for z in nm); x=X[q+qi][r]
            if nm=='cost': x=sym(x); x=x/x[0,0]; x[0,0]=1.; x=x+shift*np.diag([0]+[1.]*(len(x)-1))
            else: x=sh(x)
            D['G_'+nm]=x
    np.savez_compressed(fn,**D)
if __name__=='__main__':
    a=sys.argv; m,I,Lw,alt=map(int,a[1:5]); LG,A=int(a[5]),int(a[6]); de=float(a[7]); mm=eval('dict('+a[8]+')'); lt=bool(int(a[9]))
    p1=p1_of(A,de); t0=time.time(); pr=build(m,I,Lw,mesh(p1,A,de,**mm),LG,A,de,extra=altwords(alt) if alt>3 else None,ltail=lt)
    print('nodes',[c.nT for c in pr.classes],'W3',[c.W3 for c in pr.classes],'Lp',pr.Lp,'p1 %.4f'%p1,'build %.0fs'%(time.time()-t0),flush=True)
    if 'chk' in a:
        for f,z in ((lambda k:np.exp(-k*k/2),9.),(lambda k:1/(1+k*k)**2,25.)): check(pr,state_vec(pr,f,z))
    if 'nos' in a: sys.exit()
    o=solve(pr.classes,pr.Lp,pr.blocks,pr.Ed,pr.tail,log='v' if 'v' in a else 'log' in a)
    fn=[x for x in a if x.endswith('.npz')]
    if fn: save_cert(pr,o,fn[0],Lw,altwords(alt) if alt>3 else None)
    print(' '.join(a[1:10]),'R_X = %.5f (dual %.5f) gap %.1e dinf %.1e %.0fs'%(.5/o['prim'],.5/o['dual'],o['gap'],o['dinf'],time.time()-t0),flush=True)
