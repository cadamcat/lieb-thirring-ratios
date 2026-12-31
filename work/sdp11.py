# Certificate-form SDP, version 11: scale kernels = exponentials e^{-al|t|} (powers of the side ratio), state-space (rational) positivity, constant kernels.
import numpy as np, sys, time
from words3 import *
from sdp8 import Patch,Prob,Cls,words_class,altwords,VERT,S3,dy,gl
from lp2 import zonal
from ipm3 import solve
def mesh(pg=(0,.01,.03),pI=(.03,.08,.16,.27,.39,.5),nu=3,nug=2,z=4,nmu=2,Lg=None,L=None,dx=3,dyy=3,dl=3,lin=1,lk=1):
    """grouped patch on p in pg, ungrouped region I on pI, region II (z cells, nmu), line patches"""
    ln=lambda n: dy(np.linspace(0,1,n+1),16); zs=ln(z) if np.isscalar(z) else np.array(z,float); mus=ln(nmu) if np.isscalar(nmu) else np.array(nmu,float); us=ln(nu) if np.isscalar(nu) else np.array(nu,float); ug=ln(nug) if np.isscalar(nug) else np.array(nug,float)
    pg=dy(pg,24); pI=dy(pI,24); ref=lambda x: np.r_[np.concatenate([np.linspace(a,b,lk+1)[:-1] for a,b in zip(x[:-1],x[1:])]),x[-1]]
    Lg=dy(ref(pg) if Lg is None else Lg,24); L=dy(ref(pI) if L is None else L,24)
    return [(Patch('0',pg,ug,dx,dyy),True),(Patch('I',pI,us,dx,dyy),False),(Patch('II',zs,mus,dx,dyy),False),(Patch('L',Lg,None,dl),True),(Patch('L',L,None,dl),False)]
def build(m,I,Lw,patches,LG,als,extra=None,cmode='f'):
    pr=Prob(); pr.m=m; pr.I=I; pr.LG=LG; pr.als=als=[float(a) for a in als]; pr.patches=patches; na=len(als)
    info=[words_class(m,I,Lw,g,extra) for g in (False,True)]
    Lp=max(len(k)//2 for inf in info for k in inf[2] if len(set(k))==2); Lp=max(Lp,m+1,2*I); pr.Lp=Lp; cl=[]
    for gi_,(blocks,ents,names,W) in enumerate(info):
        c=Cls(); c.grouped=bool(gi_); c.names=names; c.blocks=blocks; c.patches=[P for P,g in patches if g==c.grouped]
        if not c.patches: continue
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
        c.Ipair=np.concatenate([np.stack([P.I1,P.Iq]+([] if c.grouped else [P.Ip]),1) for P in c.patches]); c.I1=np.concatenate([P.I1 for P in c.patches]); c.CV={}
        for key,q in W.items():
            v=np.zeros(We)
            for i,x in q.items(): v[ext[i]]+=x
            c.CV[key]=v
        for key in list(c.CV):
            if key[0]==2: c.CV[(0,)+key[1:]]=c.CV[key]-c.CV[(1,)+key[1:]]
        cat=lambda f: np.concatenate([f(P) for P in c.patches]); c.isl=cat(lambda P:np.full(P.n,P.kind=='L')); c.om=[cat(lambda P:P.g['om'][v]) for v in range(3)]; c.kr=[cat(lambda P:P.g['kr'][v]) for v in range(3)]
        c.pw=[cat(lambda P:P.g['p']),cat(lambda P:P.g['q']),cat(lambda P:P.g['p']/P.g['q'])]
        def tocoef(v,c=c):
            o_=0;r_=[]
            for P in c.patches: r_.append(P.coef(v[o_:o_+P.n])); o_+=P.n
            return np.concatenate(r_)
        c.tocoef=tocoef; c.scale=1/c.Ipair.max(1); c.pf=c.Ipair*c.scale[:,None]; cl.append(c)
    return globalpart(pr,cl,m,I,LG,als,na,Lp)
def globalpart(pr,cl,m,I,LG,als,na,Lp):
    classes=cl; pr.classes=classes; lowI=[(i,j) for i in range(I) for j in range(i+1)]; full=[(i,j) for i in range(I) for j in range(I)]
    dim=getattr(pr,'dim',3); rho=getattr(pr,'rho',[.7]); nt_=1 if dim==3 else len(rho)
    bl=[('T',l) for l in range(LG+1)]+[('tail',e+2*h) for h in range(nt_) for e in (0,1)]+[('rest',e) for e in (0,1)]; fams=getattr(pr,'fams',(0,1)); fsz=getattr(pr,'fsz',{}); nz=sum((len(bl)-1)*(z_*(z_+1)//2) for z_ in (fsz.get(f_,I) for f_ in fams)); pr.nz=nz
    ny=sum(c.nT*c.W3 for c in classes); nt=Lp+nz+1; pr.ny=ny; pr.N=ny+nt; pr.nt=nt
    class Row:
        __slots__=('d','t')
        def __init__(s,d=None,t=None): s.d={} if d is None else d; s.t=np.zeros(nt) if t is None else t
        def __add__(s,o):
            if isinstance(o,(int,float)): return s
            d=dict(s.d)
            for k,v in o.d.items(): d[k]=d[k]+v if k in d else v
            return Row(d,s.t+o.t)
        __radd__=__add__
        def __rmul__(s,x): return Row({k:x*v for k,v in s.d.items()},x*s.t)
        def __neg__(s): return -1.*s
        def __sub__(s,o): return s+(-o)
    def row(ker,sg,i,j,sy=False):   # ker: per class list of 3 coefficient arrays (already tocoef/scale)
        d={}
        for ci,c in enumerate(classes):
            for v in range(len(ker[ci])):
                k_=ker[ci][v]
                if k_ is None: continue
                for (a_,b_,w_) in (((i,j,.5),(j,i,.5)) if sy else ((i,j,1.),)):
                    for s_ in ((0,1) if sg==2 else (sg,)):
                        key=(ci,s_,v,a_,b_); d[key]=d[key]+w_*k_ if key in d else w_*k_
        return Row(d)
    def cz(f):  # coefficient arrays of a weight function f(c,v)
        o=[]
        for c in classes:
            q=[]
            for v in range(len(c.om)): x=f(c,v); q.append(c.tocoef(x)/c.scale if np.any(x) else None)
            o.append(q)
        return o
    def ql(l,x=1.):
        t=np.zeros(nt)
        if l>0: t[l-1]=x
        return Row(None,t)
    def zv(i): t=np.zeros(nt); t[Lp+i]=1; return Row(None,t)
    cosv=lambda c,v: (1-c.om[v]) if v%3<2 else (-1+c.om[v])
    G=[];Ed={}; d=m+2; low=[(i,j) for i in range(d) for j in range(i+1)]; E=np.zeros((len(low),d,d)); ro=[]
    cdim=getattr(pr,'cdim',dim); kc=cz(lambda c,v: np.where(c.isl,0,cdim*cosv(c,v)*getattr(c,'krc',c.kr)[v]))
    for q,(i,j) in enumerate(low):
        E[q,i,j]=E[q,j,i]=1
        if i==0: r=Row(); r.t[-1]=1
        elif j==0: r=.5*(ql(i-1)+ql(i))
        else: r=row(kc,2,i-1,j-1,True)
        ro.append(r)
    Ed['cost']=E; G.append(('cost',ro)); pr.gname=['cost']
    Cm=np.array([[2*np.sqrt(a*b)/(a+b) for b in als] for a in als]); Li=np.linalg.inv(np.linalg.cholesky(Cm)); pr.Li=Li   # orthonormal rational basis
    def mkEd(I):
        lowI=[(i,j) for i in range(I) for j in range(i+1)]; full=[(i,j) for i in range(I) for j in range(I)]
        if 'I%d'%I in Ed: return lowI,full
        EI=np.zeros((len(lowI),I,I))
        for q,(i,j) in enumerate(lowI): EI[q,i,j]=EI[q,j,i]=1
        # state-space block: basis {y}x I, {sqrt(2a) f_a} x I ; values: Delta_ij (lowI), F^a_ij (full)
        dS=(na+1)*I; ES=np.zeros((len(lowI)+na*I*I,dS,dS)); q=0
        for i,j in lowI: ES[q,i,j]=ES[q,j,i]=1; q+=1
        for a in range(na):
            for i,j in full:
                def add(r,s,x):
                    ES[q,r,s]+=x
                    if r!=s: ES[q,s,r]+=x
                ca=np.sqrt(2*als[a]); add(i,(a+1)*I+j,.5*ca)      # <y_i,f_aj> = F/2
                for b in range(na):                                # <f_bi,f_aj> contains <y_i,f_aj>/(a+b) ; symmetric completion
                    x=.5*ca*np.sqrt(2*als[b])/(als[a]+als[b]); r,s=(b+1)*I+i,(a+1)*I+j
                    if r==s: ES[q,r,s]+=2*x
                    else: ES[q,r,s]+=x; ES[q,s,r]+=x
                q+=1
        Qb=np.eye(dS); Qb[I:,I:]=np.kron(Li,np.eye(I)); ES=np.einsum('ab,rbc,dc->rad',Qb,ES,Qb); ES=.5*(ES+ES.transpose(0,2,1)); Ed['S%d'%I]=ES; Ed['I%d'%I]=EI; return lowI,full
    def ZN(l,x):   # dim(H_l) * normalized Gegenbauer polynomial on S^{dim-1}
        lam=dim/2-1; C=[1+0*x,2*lam*x]
        for n in range(1,l): C.append((2*(n+lam)*x*C[n]-(n+2*lam-1)*C[n-1])/(n+1))
        return C[l]*(l+lam)/lam
    def tailw(e,h=0):
        if dim>=4:
            ro=rho[h]; l0=LG+1 if (LG+1)%2==e else LG+2; sg_=1 if e==0 else -1
            def f(c,v):
                x=np.clip(cosv(c,v),-1,1); P=lambda z:(1-ro*ro)/(1-2*ro*z+ro*ro)**(dim/2); return np.where(c.isl,0,(.5*(P(x)+sg_*P(-x))-sum(ro**l*ZN(l,x) for l in range(e,LG+1,2)))/ro**l0*c.kr[v]/nt_)
            return f
        if dim==2:
            ro=rho[h]; l0=LG+1 if (LG+1)%2==e else LG+2
            def f(c,v):    # sum_{j>=0} 2 rho^{2j} cos((l0+2j) phi) = Re 2 e^{i l0 phi}/(1-rho^2 e^{2 i phi})
                ph=np.arccos(np.clip(cosv(c,v),-1,1)); return np.where(c.isl,0,2*np.real(np.exp(1j*l0*ph)/(1-ro*ro*np.exp(2j*ph)))*c.kr[v]/nt_)
            return f
        l0=LG+1 if (LG+1)%2==e else LG+2; sgn=1 if e==0 else -1
        def f(c,v):
            om=np.maximum(np.where(c.isl,1.,c.om[v]),1e-200); cc=1-om
            Ks=(2*om)**-.5-sum(zonal(l,3,cc) for l in range(LG+1)); Kr=(2*(2-om))**-.5-sum(zonal(l,3,-cc) for l in range(LG+1))
            g=.5*(Ks+sgn*Kr) if v%3<2 else .5*(Kr+sgn*Ks); return np.where(c.isl,0,(2*l0+1)*g*c.kr[v])
        return f
    wT=(lambda l:(lambda c,v: np.where(c.isl,0,ZN(l,np.clip(cosv(c,v),-1,1))*c.kr[v]))) if dim>=4 else (lambda l:(lambda c,v: np.where(c.isl,0,(2*l+1)*zonal(l,3,cosv(c,v))*c.kr[v]))) if dim==3 else (lambda l:(lambda c,v: np.where(c.isl,0,(2 if l else 1)*np.cos(l*np.arccos(np.clip(cosv(c,v),-1,1)))*c.kr[v])))
    wL=lambda e:(lambda c,v: np.where(c.isl,(.5 if (v%3<2 or e==0) else -.5)*c.kr[v],0))
    def wR(e):
        fs=[wT(l) for l in range(e,LG+1,2)]+[tailw(e,h) for h in range(nt_)]; fL=wL(e); return lambda c,v: fL(c,v)-sum(f(c,v) for f in fs)
    wf=[wT(l) for _,l in bl[:LG+1]]+[tailw(e,h) for h in range(nt_) for e in (0,1)]+[wR(0),wR(1)]
    KA=[[cz(lambda c,v: f(c,v)*c.pw[v]**al) for al in als] for f in wf]; K0=[cz(f) for f in wf]
    def prodpoly(sg,i,j):
        co=defaultdict(float)
        for a in (i+j+1,abs(i-j)): co[a]+=.5
        r2=defaultdict(float)
        for a,c in co.items(): r2[a]+=c/2; r2[a+1]+=c/4; r2[abs(a-1)]+=c/4
        if sg==1: return r2
        if sg==4: return co
        if sg==5:   # joint family: (type,i) with type 0: f, type 1: g ; index = type*I0+i
            I0=fsz[5]//2; (ti,i0),(tj,j0)=divmod(i,I0),divmod(j,I0); c5=defaultdict(float)
            for a in (i0+j0+1,abs(i0-j0)): c5[a]+=.5
            if ti==tj: return c5
            q5=defaultdict(float)
            for a,c in c5.items(): q5[a]+=c/2; q5[a+1]+=c/4; q5[abs(a-1)]+=c/4
            return q5
        if sg==3:
            def mz(p,s):
                o=defaultdict(float)
                for a,c in p.items(): o[a]+=c/2; o[a+1]+=s*c/4; o[abs(a-1)]+=s*c/4
                return o
            return mz(mz(mz(co,1),-1),-1)
        o=defaultdict(float,co)
        for a,c in r2.items(): o[a]-=c
        return o
    zc=0
    for sg in fams:
        De=[]; I_=fsz.get(sg,I); lowI,full=mkEd(I_)
        for i,j in lowI: De.append(sum((ql(l,2*c) for l,c in prodpoly(sg,i,j).items() if l>0),Row()))
        rest=De
        for bi,b in enumerate(bl):
            if bi<len(bl)-1: yy=[zv(zc+q) for q in range(len(lowI))]; zc+=len(lowI); rest=[x-z for x,z in zip(rest,yy)]
            else: yy=rest
            G.append(('S%d'%I_,yy+[row(KA[bi][a],sg,i,j) for a in range(na) for i,j in full])); pr.gname.append((b[0],sg,b[1]))
            G.append(('I%d'%I_,[row(K0[bi],sg,i,j,True) for i,j in lowI])); pr.gname.append(('c'+b[0],sg,b[1]))
    pr.Ed=Ed; pr.lowI=lowI; pr.full=full; pr.blocks=[]; o_=0; tl=[]; acc=[{} for c in classes]
    for k,ro in G:
        pr.blocks.append((k,o_))
        for r in ro:
            tl.append(r.t)
            for (ci,s_,v,i,j),kk in r.d.items(): q=acc[ci].setdefault((s_,v,i,j),([],[])); q[0].append(o_); q[1].append(kk)
            o_+=1
    pr.tail=np.array(tl); pr.Rt=o_
    for ci,c in enumerate(classes):
        c.beta=sorted(k for k in c.CV if k[0]!=2); c.CVb=np.array([c.CV[k] for k in c.beta]); c.kap=[(np.array(acc[ci][k][0],int),np.array(acc[ci][k][1])) if k in acc[ci] else (np.zeros(0,int),np.zeros((0,c.nT))) for k in c.beta]
    pr.G=[(k,None) for k,_ in G]; return pr
def save_cert(pr,o,fn,Lw,extra,shift=2e-14,more={}):
    sym=lambda x:.5*(x+np.swapaxes(x,-1,-2)); sh=lambda x: sym(x)+shift*np.trace(x,axis1=-2,axis2=-1)[...,None,None]*np.eye(x.shape[-1])
    D=dict(ints=np.array([pr.m,pr.I,Lw,pr.LG]),als=np.array(pr.als),Li=pr.Li,extra=np.array(extra or [],dtype='U20'),npatch=len(pr.patches),**more); X=o['X']; q=0; per={}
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
    a=sys.argv; m,I,Lw,alt=map(int,a[1:5]); LG=int(a[5]); als=eval('['+a[6]+']'); mm=eval('dict('+a[7]+')'); t0=time.time(); ex=altwords(alt) if alt>Lw else None
    pr=build(m,I,Lw,mesh(**mm),LG,als,extra=ex,cmode='f')
    print('nodes',[c.nT for c in pr.classes],'W3',[c.W3 for c in pr.classes],'Lp',pr.Lp,'Rt',pr.Rt,'nz',pr.nz,'build %.0fs'%(time.time()-t0),flush=True)
    if 'chk' in a:
        from sdp11chk import check,state_vec
        for f,z in ((lambda k:np.exp(-k*k/2),9.),(lambda k:1/(1+k*k)**2,25.)): check(pr,f,z)
    if 'nos' in a: sys.exit()
    o=solve(pr.classes,pr.Lp,pr.blocks,pr.Ed,pr.tail,log='v' if 'v' in a else 'log' in a)
    fn=[x for x in a if x.endswith('.npz')]
    if fn: save_cert(pr,o,fn[0],Lw,ex)
    print(' '.join(a[1:]),'R_X = %.5f (dual %.5f) gap %.1e dinf %.1e it %d %.0fs'%(.5/o['prim'],.5/o['dual'],o['gap'],o['dinf'],o['iters'],time.time()-t0),flush=True)
