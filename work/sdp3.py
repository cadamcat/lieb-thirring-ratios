# Triangle SDP (numerical, moment side): bound R_X for Pi_1-projected odd-polynomial field test.
import numpy as np, sys, time
from words3 import *
from lp2 import zonal
from tri1 import tri_grid
S3='ABC'   # A=X=0, B=Y=k (|AB|=1), C=Z=l (|AC|=p,|BC|=q)
def geom(p,q):
    P,Q=p*p,q*q
    cX=(1+P-Q)/(2*p); cY=(1+Q-P)/(2*q); cZ=(P+Q-1)/(2*p*q)
    return [('A','B','C',cX,np.log(1/p),1/P),('B','A','C',cY,np.log(1/q),1/Q),('C','A','B',cZ,np.log(q/p),1/(P*Q))]
def alt(x,y,i): return (x+y)*i
def fullword(v,a,b,i,j):  # tr P_v (R_a R_v)^i P_a P_b (R_v R_b)^j  (coefs with 1/8)
    p=mul(mul(mul(P2(v),{red(alt(a,v,i)):1}),mul(P2(a),P2(b))),{red(alt(v,b,j)):1}); return trw(p),8
def plusword(v,a,b,i,j):  # tr P_v P_a (R_v R_a)^i P_v P_b (R_v R_b)^j
    p=mul(mul(mul(P2(v),P2(a)),{red(alt(v,a,i)):1}),mul(mul(P2(v),P2(b)),{red(alt(v,b,j)):1})); return trw(p),16
TAIL=True
class Prob: pass
def build(m,n,mq,LG,SG,nsg,Lw,I=None,extra=None,T=None):
    pr=Prob(); I=m+1 if I is None else I
    T=tri_grid(n,mq) if T is None else T; nT=len(T); pr.T=T
    ge=geom(T[:,0],T[:,1])
    # local blocks
    blocks=[]
    for a,b in (('A','A'),('A','B'),('A','C'),('B','B'),('B','C'),('C','C')):
        for s,t in ((1,1),(1,-1),(-1,1),(-1,-1)):
            if a==b and (s,t)==(-1,1): continue
            B=block_basis(a,s,b,t,Lw)
            if extra: B=block_basis(a,s,b,t,Lw,cands=words(S3,Lw)+[w for w in extra if len(w)>Lw])
            if a==b and s!=t: B=[u for u in B if u!={'':1}]
            if B: blocks.append((a,s,b,t,B))
    pr.blocks=blocks
    idx={}; rows=[]
    def gi(c):
        if c not in idx: idx[c]=len(idx)
        return idx[c]
    ents=[]
    for a,s,b,t,B in blocks:
        E=[]
        for i,u in enumerate(B):
            for j,v in enumerate(B[:i+1]):
                q=trw(mul(mul(mul(D2(a,s),u),D2(b,t)),adj(v)))
                E.append((i,j,[(gi(c),float(x)) for c,x in q.items()]))
        ents.append(E)
    # cost / kernel words
    def wv(fn,v,a,b):
        out={}
        for i in range(I):
            for j in range(i+1):
                x,d=fn(v,a,b,i,j); y,_=fn(v,a,b,j,i)
                q=defaultdict(float)
                for k,c in x.items(): q[gi(k)]+=4*c/d/2
                for k,c in y.items(): q[gi(k)]+=4*c/d/2
                out[(i,j)]=dict(q)
        return out
    cw=[(wv(fullword,v,a,b),wv(plusword,v,a,b)) for v,a,b,_,_,_ in ge]
    names=[None]*len(idx)
    for k,i in idx.items(): names[i]=k
    tri=[i for i,k in enumerate(names) if len(set(k))==3]; pair=[i for i,k in enumerate(names) if len(set(k))==2]
    Lp=max(len(names[i])//2 for i in pair); order={i:q for q,i in enumerate(tri)}
    pr.names=names; pr.tri=tri; W3=len(tri); pr.W3=W3; pr.Lp=Lp
    side={'AB':np.ones(nT),'AC':T[:,0]**2,'BC':T[:,1]**2}; scale=T[:,0]**2
    # extended local index: tri words, then (side,l)
    ext={}
    for i in tri: ext[i]=order[i]
    sides=['AB','AC','BC']
    for i in pair: ext[i]=W3+sides.index(''.join(sorted(set(names[i]))))*Lp+len(names[i])//2-1
    We=W3+3*Lp; pr.We=We
    pr.F=[]
    for (a,s,b,t,B),E in zip(blocks,ents):
        nb=len(B); F=np.zeros((We,nb,nb))
        for i,j,q in E:
            for w,x in q: F[ext[w],i,j]+=x; 
            if i!=j:
                for w,x in q: F[ext[w],j,i]+=x
        # normalise rows by typical size
        pr.F.append(F)
    # E_T : pairs = scale/side^2 * M_l
    pr.pf=np.array([scale/side[s] for s in sides]).T  # nT,3
    # globals: matrices over y (nT*W3), M (Lp), lam
    ny=nT*W3; N=ny+Lp+1; pr.ny=ny;pr.N=N; pr.nT=nT
    def lin(tcoef):  # tcoef: list of (weights over T (nT), dict extword->c) -> row
        r=np.zeros(N); R=r[:ny].reshape(nT,W3)
        for w,q in tcoef:
            for i,c in q.items():
                e=ext[i]
                if e<W3: R[:,e]+=w/scale*c
                else:
                    sd,l=divmod(e-W3,Lp); r[ny+l]+=c*np.sum(w/side[sides[sd]])
        return r
    wT=T[:,2]
    G=[]  # list of (dim, F0, rows (dim(dim+1)/2, N))
    low=[(i,j) for i in range(I) for j in range(i+1)]
    def ql(l):  # moment vector for q_l
        r=np.zeros(N); 
        if l>0: r[ny+l-1]=1
        return r
    # 1. [[lam, m/2],[m/2, c(y)]]
    d=m+2; ro=[];
    for i in range(d):
        for j in range(i+1):
            r=np.zeros(N)
            if i==0: r[-1]=1
            elif j==0: r=.5*(ql(i-1)+ql(i))
            else: r=lin([(3*c*k*wT,cw[v][0][(i-1,j-1)]) for v,(_,_,_,c,t,k) in enumerate(ge)])
            ro.append(r)
    G.append((d,np.array(ro)))
    # 2. modes
    ss=np.linspace(0,SG,nsg) if nsg>1 else np.array([0.]); ds=ss[1]-ss[0] if nsg>1 else SG
    base={}
    for sg in (0,1):  # 0: s=- (full - plus), 1: s=+
        for v in range(3):
            for ij in low:
                f,pq=cw[v][0][ij],cw[v][1][ij]
                q=defaultdict(float)
                if sg==0:
                    for k_,c in f.items(): q[k_]+=c
                    for k_,c in pq.items(): q[k_]-=c
                else: q.update(pq)
                base[(sg,v,ij)]=lambda w,q=dict(q): lin([(w,q)])
    # precompute rows as function of T weight: use matrices  (nT*We)
    modes=[]
    summ={(sg,ij):np.zeros(N) for sg in (0,1) for ij in low}
    # vectorised: for each (sg,v,ij) coefficient vector over ext words
    CV={}
    for (sg,v,ij) in base:
        f,pq=cw[v][0][ij],cw[v][1][ij]; vec=np.zeros(We)
        if sg==0:
            for k_,c in f.items(): vec[ext[k_]]+=c
            for k_,c in pq.items(): vec[ext[k_]]-=c
        else:
            for k_,c in pq.items(): vec[ext[k_]]+=c
        CV[(sg,v,ij)]=vec
    sidearr=np.array([side[s] for s in sides])
    for l in range(LG+1):
        for j,s in enumerate(ss):
            ker=[(2*l+1)*zonal(l,3,c)*(1 if j==0 else 2)*ds/(2*np.pi)*np.sinc(ds*t/(2*np.pi))**2*np.cos(s*t)*k*wT for _,_,_,c,t,k in ge]
            for sg in (0,1):
                ro=[]
                for ij in low:
                    r=np.zeros(N); R=r[:ny].reshape(nT,W3)
                    for v in range(3):
                        vec=CV[(sg,v,ij)]; R+=np.outer(ker[v]/scale,vec[:W3])
                        for sd in range(3): r[ny:ny+Lp]+=np.sum(ker[v]/sidearr[sd])*vec[W3+sd*Lp:W3+(sd+1)*Lp]
                    summ[(sg,ij)]+=r; ro.append(r)
                G.append((I,np.array(ro)))
    # tail generators: closed-form kernels S1=(2cosh t-2cos)^-1, S2=(..)^-1/2
    from lp2 import pls
    def coef1(l,s): return 2*np.pi*pls(l,s,3)/(2*l+1)
    def coef2(l,s): return 1/((l+.5)**2+s*s)
    smax=[coef1(LG+1,0.),coef2(LG+1,0.)]
    x_,w_=np.polynomial.legendre.leggauss(400)
    def Ql(l,z): # Legendre Q for z>1 by the tail-stable integral  Q_l(z)=2^{-l-1} int (1-x^2)^l/(z-x)^{l+1}
        z=np.asarray(z); th=(x_+1)/2*np.pi; W=w_/2*np.pi   # x=cos th
        # use Q_l(z)=int_0^inf (z+sqrt(z^2-1) cosh u)^{-l-1} du
        u=(x_+1)*20.; wu=w_*20.; r=np.sqrt(z*z-1)
        return np.array([np.sum(wu*(zz+rr*np.cosh(u))**(-l-1.)) for zz,rr in zip(z.ravel(),r.ravel())]).reshape(z.shape)
    tail=[]
    for q_,mx in ((0,smax[0]),(1,smax[1])):
        ker=[]
        for _,_,_,c,t,k in ge:
            if q_==0: g_=1/(2*np.cosh(t)-2*c)-sum((2*l+1)/2*Ql(l,np.cosh(t))*zonal(l,3,c) for l in range(LG+1))
            else: g_=(2*np.cosh(t)-2*c)**-.5-sum(np.exp(-(l+.5)*np.abs(t))*zonal(l,3,c) for l in range(LG+1))
            ker.append(g_*k*wT)
        dct={}
        for sg in (0,1):
            for ij in low:
                r=np.zeros(N); R=r[:ny].reshape(nT,W3)
                for v in range(3):
                    vec=CV[(sg,v,ij)]; R+=np.outer(ker[v]/scale,vec[:W3])
                    for sd in range(3): r[ny:ny+Lp]+=np.sum(ker[v]/sidearr[sd])*vec[W3+sd*Lp:W3+(sd+1)*Lp]
                dct[(sg,ij)]=r/mx
        tail.append(dct)
    # 3. Bessel: Delta - sum modes >=0
    def prodpoly(sg,i,j):  # moments of h_i h_j r^2 (sg=1), h_i h_j (1-r^2) (sg=0) in q_l
        # T_a T_b = (T_{a+b}+T_{|a-b|})/2 ; h_i h_j = (T_{2(i+j+1)}+T_{2|i-j|})/2 ; r^2=(1+T_2)/2
        co=defaultdict(float)
        for a in (i+j+1,abs(i-j)): co[a]+=.5
        r2=defaultdict(float)
        for a,c in co.items(): r2[a]+=c/2; r2[a+1]+=c/4; r2[abs(a-1)]+=c/4
        if sg==1: return r2
        o=defaultdict(float,co)
        for a,c in r2.items(): o[a]-=c
        return o
    for sg in (0,1):
        ro=[]
        for ij in low:
            r=np.zeros(N)
            for l,c in prodpoly(sg,*ij).items():
                if l>0: r[ny+l-1]+=2*c     # T_{2l} = 2 q_l + (-1)^l ; constants must cancel
            ro.append(r-summ[(sg,ij)])
        if TAIL:
            r1=np.array([tail[0][(sg,ij)] for ij in low]); r2=np.array([tail[1][(sg,ij)] for ij in low]); ro=np.array(ro)
            G.append((I,ro-2*r1+r2)); G.append((I,r1-r2)); G.append((I,r2))
        else: G.append((I,np.array(ro)))
    pr.G=G; pr.low=low; pr.m=m; pr.I=I
    return pr
def svecmaps(d):
    low=[(i,j) for i in range(d) for j in range(i+1)]
    E=np.zeros((len(low),d,d))
    for q,(i,j) in enumerate(low): E[q,i,j]=1;E[q,j,i]=1
    return low,E
def solve(pr,it=80,tol=2e-5,log=True,sigma0=1e3,x0=1.):
    """min lam  s.t. all blocks PSD, M_1=1."""
    nT,W3,We,Lp,ny,N=pr.nT,pr.W3,pr.We,pr.Lp,pr.ny,pr.N
    import scipy.sparse as sps
    F=pr.F; nb=[f.shape[1] for f in F]; Fsp=[sps.csr_matrix(f.reshape(len(f),-1)) for f in F]
    # normalise each local basis by scaling: diag of gram at reference
    Gd={}
    for d,ro in pr.G: Gd.setdefault(d,[]).append(ro)
    Gb=[(d,np.array(r)) for d,r in Gd.items()] # (count, low, N)
    Em={d:svecmaps(d)[1] for d,_ in Gb}
    # variables free: y (ny), M_2..M_Lp, lam  ; M_1 fixed = 1
    y=np.zeros(N); y[ny:ny+Lp]=0; y[ny]=1.; y[-1]=1.
    if getattr(pr,'yref',None) is not None: y=pr.yref.copy(); y[ny:ny+Lp]/=1.; y[-1]=1.
    free=np.r_[np.arange(ny+1,ny+Lp),N-1]; nm=len(free)
    def ext(y):
        Y=np.zeros((nT,We)); Y[:,:W3]=y[:ny].reshape(nT,W3)
        for s in range(3): Y[:,W3+s*Lp:W3+(s+1)*Lp]=pr.pf[:,s:s+1]*y[ny:ny+Lp]
        return Y
    def Sof(y):
        Y=ext(y); return [(sf.T@Y.T).T.reshape(nT,f.shape[1],f.shape[1]) for f,sf in zip(F,Fsp)],[np.einsum('kq,qij->kij',ro@y,Em[d]) for d,ro in Gb]
    S0,Sg0=Sof(y)
    pr_s=pr.pf.min()
    Sl=[np.broadcast_to(np.eye(n)*sigma0,(nT,n,n)).copy() for n in nb]; x0=sigma0 if x0 is None else x0; Xl=[np.broadcast_to(np.eye(n)*x0,(nT,n,n)).copy() for n in nb]
    Sg=[np.broadcast_to(np.eye(d)*sigma0,(len(ro),d,d)).copy() for d,ro in Gb]; Xg=[s.copy()*x0/sigma0 for s in Sg]
    ntot=sum(nT*n for n in nb)+sum(len(ro)*d for d,ro in Gb)
    c=np.zeros(N); c[-1]=1
    pfE=np.zeros((nT,3*Lp,Lp))
    for s in range(3):
        for l in range(Lp): pfE[:,s*Lp+l,l]=pr.pf[:,s]
    def adjoint(Al,Ag): # sum tr F_k A
        r=np.zeros(N); L=sum((sf@A.reshape(nT,-1).T).T for sf,A in zip(Fsp,Al))
        r[:ny]=L[:,:W3].ravel(); r[ny:ny+Lp]=np.einsum('tel,te->l',pfE,L[:,W3:])
        for (d,ro),A in zip(Gb,Ag): r+=np.einsum('kqn,kq->n',ro,np.einsum('qij,kij->kq',Em[d],A),optimize=True)
        return r
    maskfree=np.zeros(N,bool); maskfree[:ny]=True; maskfree[free]=True
    sym=lambda A:.5*(A+np.swapaxes(A,-1,-2))
    def steplen(S,D):
        try: L=np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            S=S+1e-13*np.trace(S,axis1=-2,axis2=-1)[...,None,None]*np.eye(S.shape[-1])
            try: L=np.linalg.cholesky(S)
            except np.linalg.LinAlgError: return 0.
        Li=np.linalg.inv(L); ev=np.linalg.eigvalsh(sym(Li@D@np.swapaxes(Li,-1,-2))); mn=ev.min(); return 1. if mn>=0 else min(1.,-1/mn)
    t0=time.time()
    for k in range(it):
        Fy,Fg=Sof(y); Rl=[s-f for s,f in zip(Sl,Fy)]; Rg=[s-f for s,f in zip(Sg,Fg)]
        rd=(c-adjoint(Xl,Xg)); rd[~maskfree]=0
        gap=sum(np.sum(x*s) for x,s in zip(Xl,Sl))+sum(np.sum(x*s) for x,s in zip(Xg,Sg)); mu=gap/ntot
        pinf=np.sqrt(sum(np.sum(r**2) for r in Rl)+sum(np.sum(r**2) for r in Rg)); dinf=np.linalg.norm(rd)
        # dual objective: -sum tr F0 X with F0 = M_1 column
        a=adjoint(Xl,Xg); dobj=-a[ny]
        if log and (k%5==0 or gap<tol): print('  %2d lam %.6f dual %.6f R %.5f/%.5f gap %.1e pinf %.1e dinf %.1e %.0fs'%(k,y[-1],dobj,.5/y[-1],.5/dobj if dobj>0 else np.inf,gap,pinf,dinf,time.time()-t0),flush=True)
        if gap<tol and pinf<tol and dinf<tol*10: break
        Sli=[np.linalg.inv(s) for s in Sl]; Sgi=[np.linalg.inv(s) for s in Sg]
        # Schur
        Mh=np.zeros((nT,We,We))
        for f,sf,X,Si in zip(F,Fsp,Xl,Sli):
            n=f.shape[1]; CH=max(1,int(4e7/(We*n*n)))
            for a_ in range(0,nT,CH):
                x=X[a_:a_+CH]; tt=len(x)
                XF=(x.transpose(0,2,1).reshape(tt*n,n)@f.transpose(1,0,2).reshape(n,We*n)).reshape(tt,n,We,n).transpose(0,2,1,3) # X sym
                XFS=XF.reshape(tt,We*n,n)@Si[a_:a_+CH]
                Mh[a_:a_+CH]+=(sf@XFS.reshape(tt*We,n*n).T).T.reshape(tt,We,We)
        Mh=sym(Mh)
        D=Mh[:,:W3,:W3]; Bt=np.einsum('twe,tel->twl',Mh[:,:W3,W3:],pfE,optimize=True); Hm=np.einsum('tea,tef,tfb->ab',pfE,Mh[:,W3:,W3:],pfE,optimize=True)
        reg=1e-14*np.einsum('tii->t',D)[:,None,None]/W3*np.eye(W3); D=D+reg
        # border columns: M_2.., lam, then G rows (scaled)
        Ks=[];Grow=[]
        for (d,ro),X,Si in zip(Gb,Xg,Sgi):
            E=Em[d]; K=np.einsum('qij,kjl,rlm,kmi->kqr',E,X,E,Si,optimize=True); Ks.append(sym(K)); Grow.append(ro)
        # factor K = L L^T, use rows L^T G so that M += (L^T G)^T (L^T G)
        GG=np.concatenate([ (np.swapaxes(np.linalg.cholesky(K+1e-15*np.trace(K,axis1=1,axis2=2)[:,None,None]*np.eye(K.shape[1])),1,2)@ro).reshape(-1,N) for K,ro in zip(Ks,Grow)])
        ng=len(GG); Lf=np.linalg.cholesky(D)
        Bm=np.zeros((nT,W3,nm)); Bm[:,:,:Lp-1]=Bt[:,:,1:]
        GT=GG[:,:ny].reshape(ng,nT,W3).transpose(1,2,0)
        BB=np.concatenate([Bm,GT],2); LB=np.linalg.solve(Lf,BB)
        Hs=np.zeros((nm+ng,nm+ng)); Hs[:Lp-1,:Lp-1]=Hm[1:,1:]; Hs[nm:,nm:]=-np.eye(ng); Hs[nm:,:nm]=GG[:,free]; Hs[:nm,nm:]=GG[:,free].T
        LBf=LB.reshape(-1,nm+ng) if False else LB.transpose(2,0,1).reshape(nm+ng,-1); Hs-=LBf@LBf.T
        import scipy.linalg as sl
        lu=sl.lu_factor(Hs)
        def msolve(r):
            ry=r[:ny].reshape(nT,W3,1); z=np.linalg.solve(Lf,ry); rb=np.r_[r[free],np.zeros(ng)]-LBf@z.reshape(nT,W3).ravel()
            u=sl.lu_solve(lu,rb); zz=z[:,:,0]-np.einsum('twb,b->tw',LB,u); dy=np.linalg.solve(np.swapaxes(Lf,1,2),zz[:,:,None])[:,:,0]
            o=np.zeros(N); o[:ny]=dy.ravel(); o[free]=u[:nm]; return o
        def direction(muT,corr=None):
            Al=[];Ag=[]
            for i,(X,Si,R) in enumerate(zip(Xl,Sli,Rl)):
                A=muT*Si+sym(X@R@Si); 
                if corr: A=A-sym(corr[0][i]@corr[1][i]@Si)
                Al.append(A)
            for i,(X,Si,R) in enumerate(zip(Xg,Sgi,Rg)):
                A=muT*Si+sym(X@R@Si)
                if corr: A=A-sym(corr[2][i]@corr[3][i]@Si)
                Ag.append(A)
            r=adjoint(Al,Ag)-c; r[~maskfree]=0; dy=msolve(r)
            # one refinement
            def Mv(v):
                fy,fg=Sof(v); z=adjoint([sym(X@f@Si) for X,f,Si in zip(Xl,fy,Sli)],[sym(X@f@Si) for X,f,Si in zip(Xg,fg,Sgi)]); z[~maskfree]=0; return z
            dy=dy+msolve(r-Mv(dy))
            fy,fg=Sof(dy); dSl=[f-R for f,R in zip(fy,Rl)]; dSg=[f-R for f,R in zip(fg,Rg)]
            # dX = mu S^-1 - X - sym(X dS S^-1) - corr
            dXl=[];dXg=[]
            for i,(X,Si,ds) in enumerate(zip(Xl,Sli,dSl)):
                A=muT*Si-X-sym(X@ds@Si)
                if corr: A=A-sym(corr[0][i]@corr[1][i]@Si)
                dXl.append(A)
            for i,(X,Si,ds) in enumerate(zip(Xg,Sgi,dSg)):
                A=muT*Si-X-sym(X@ds@Si)
                if corr: A=A-sym(corr[2][i]@corr[3][i]@Si)
                dXg.append(A)
            return dy,dSl,dSg,dXl,dXg
        dy,dSl,dSg,dXl,dXg=direction(0.)
        ap=min([steplen(s,d) for s,d in zip(Sl,dSl)]+[steplen(s,d) for s,d in zip(Sg,dSg)]); ad=min([steplen(s,d) for s,d in zip(Xl,dXl)]+[steplen(s,d) for s,d in zip(Xg,dXg)])
        g2=sum(np.sum((x+ad*dx)*(s+ap*ds)) for x,dx,s,ds in zip(Xl+Xg,dXl+dXg,Sl+Sg,dSl+dSg)); sig=max((g2/gap)**2,1e-3) if g2>0 else .1
        sig=min(sig,1.)
        if min(ap,ad)<.1: sig=max(sig,.5)
        dy,dSl,dSg,dXl,dXg=direction(sig*mu,(dXl,dSl,dXg,dSg))
        ap=.95*min([steplen(s,d) for s,d in zip(Sl,dSl)]+[steplen(s,d) for s,d in zip(Sg,dSg)]); ad=.95*min([steplen(s,d) for s,d in zip(Xl,dXl)]+[steplen(s,d) for s,d in zip(Xg,dXg)])
        ap=min(1.,ap/.95*.95); 
        y=y+ap*dy; Sl=[s+ap*d for s,d in zip(Sl,dSl)]; Sg=[s+ap*d for s,d in zip(Sg,dSg)]; Xl=[s+ad*d for s,d in zip(Xl,dXl)]; Xg=[s+ad*d for s,d in zip(Xg,dXg)]
        if log=='v':
            stp=[('Sl%d'%i,steplen(s,d)) for i,(s,d) in enumerate(zip(Sl,dSl))]+[('Sg%d'%i,steplen(s,d)) for i,(s,d) in enumerate(zip(Sg,dSg))]; std=[('Xl%d'%i,steplen(s,d)) for i,(s,d) in enumerate(zip(Xl,dXl))]+[('Xg%d'%i,steplen(s,d)) for i,(s,d) in enumerate(zip(Xg,dXg))]
            print('    ap %.3f ad %.3f sig %.1e'%(ap,ad,sig),sorted(stp,key=lambda q:q[1])[:3],sorted(std,key=lambda q:q[1])[:3])
        Xl=[x+1e-15*np.trace(x,axis1=1,axis2=2)[:,None,None]*np.eye(x.shape[1]) for x in Xl]; Xg=[x+1e-15*np.trace(x,axis1=1,axis2=2)[:,None,None]*np.eye(x.shape[1]) for x in Xg]
        if max(ap,ad)<1e-4: print('stall',ap,ad); break
    return dict(lam=y[-1],dual=dobj,y=y,Xl=Xl,Xg=Xg,Sl=Sl,Sg=Sg,gap=gap,pinf=pinf,dinf=dinf)
if __name__=='__main__':
    a=sys.argv; m,n,mq,LG=map(int,a[1:5]); SG=float(a[5]); nsg,Lw=int(a[6]),int(a[7]); I=int(a[8]) if len(a)>8 else None
    t0=time.time(); pr=build(m,n,mq,LG,SG,nsg,Lw,I); print('T',pr.nT,'W3',pr.W3,'Lp',pr.Lp,'blocks',[len(b[4]) for b in pr.blocks],'global',len(pr.G),'build %.0fs'%(time.time()-t0),flush=True)
    o=solve(pr); print('m',m,'grid',n,mq,'LG',LG,SG,nsg,'Lw',Lw,'R_X = %.5f (dual %.5f)'%(.5/o['lam'],.5/o['dual']))
