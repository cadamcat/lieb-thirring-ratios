# Scalar (elliptope) relaxation of the momentum-triangle certificate for the Pi_1-projected field test.
import numpy as np, sys, time
import scipy.sparse as sp
from scipy.optimize import linprog
from numpy.polynomial import chebyshev as Ch
from lp2 import zonal
def tri_grid(n,mq):
    out=[]
    e=(np.arange(n+1)/n)**1.3
    for i in range(n):
        p=.5*(e[i]+e[i+1]); lo=max(p,1-p)
        for j in range(mq):
            qa=lo+(1-lo)*j/mq; qb=lo+(1-lo)*(j+1)/mq; q=.5*(qa+qb)
            w=4*p*q*(e[i+1]-e[i])*(qb-qa)/4; out.append((p,q,w))
    return np.array(out)
def geom(p,q):
    P,Q=p*p,q*q
    cX=(1+P-Q)/(2*p); cY=(1+Q-P)/(2*q); cZ=(P+Q-1)/(2*p*q)
    # (cos, t, 1/(sa sb)^2)
    return [(cX,np.log(1/p),1/P),(cY,np.log(1/q),1/Q),(cZ,np.log(q/p),1/(P*Q))]
def hval(coef,r): return sum(c*np.cos((2*i+1)*np.arccos(np.clip(r,-1,1))) for i,c in enumerate(coef))
def solve(coef,n=10,mq=8,nodes=None,LG=10,SG=10.,nsg=21,rounds=40,G=True,D=True,tol=2e-4,log=True):
    nodes=np.array([0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.]) if nodes is None else nodes
    N=len(nodes); H=hval(coef,nodes); H[0]=0
    T=tri_grid(n,mq); nT=len(T); g=geom(T[:,0],T[:,1])
    K=np.array([3*c*w for c,t,w in g])            # K_X,K_Y,K_Z
    ss=np.linspace(0,SG,nsg); ds=ss[1]-ss[0]
    GC=[]
    for l in range(LG+1):
        for j,s in enumerate(ss):
            GC.append(sum((2*l+1)*zonal(l,3,c)*(1 if j==0 else 2)*ds/(2*np.pi)*np.sinc(ds*t/(2*np.pi))**2*np.cos(s*t)*w for c,t,w in g))
    GC=np.array(GC).T if G else np.zeros((nT,0)); nG=GC.shape[1]
    # vars: t, beta, b(nG), D[T,side(1,q,p),node1..]
    nd=N-1; ND=nT*3*nd; nv=2+nG+ND
    def idx(T_,s,k): return 2+nG+T_*3*nd+s*nd+(k-1)
    a,b,c=np.meshgrid(range(N),range(N),range(N),indexing='ij'); a,b,c=a.ravel(),b.ravel(),c.ravel()
    ra,rb,rc=nodes[a],nodes[b],nodes[c]; ha,hb,hc=H[a],H[b],H[c]
    abc=ra*rb*rc; okm=(1-2*abc-ra**2-rb**2-rc**2>=-1e-12)
    okp=(1+2*abc-ra**2-rb**2-rc**2>=-1e-12)
    W=np.array([ha*hc*rb,ha*hb*rc,hb*hc*ra])     # X: sides 1,p ; F on q
    GS=GC.sum(1)
    rows=[];rhs=[]; I=[];J=[];V=[];B=[]; nr=0; seen=set()
    def add(T_,m,e):
        nonlocal nr
        key=(T_,m,e)
        if key in seen: return
        seen.add(key)
        # e*(K.W + (GC@b - beta*GS)*abc) - D <= 0
        if nG and abc[m]>0:
            I.extend([nr]*(nG+1)); J.extend(range(1,2+nG)); V.append(-e*abc[m]*GS[T_]); V.extend(e*abc[m]*GC[T_])
        for s,k in ((0,a[m]),(1,b[m]),(2,c[m])):
            if k>0: I.append(nr);J.append(idx(T_,s,k));V.append(-1.)
        B.append(-e*(K[:,T_]@W[:,m])); nr+=1
    init=[m for m in range(len(a)) if (a[m] in (0,N//2,N-1) and b[m] in (0,N//2,N-1) and c[m] in (0,N//2,N-1)) or (b[m]==0 and c[m]==0) or (a[m]==0 and c[m]==0) or (a[m]==0 and b[m]==0)]
    for T_ in range(nT):
        for m in init:
            if okp[m] and m: add(T_,m,1)
            if okm[m] and abc[m]>0: add(T_,m,-1)
    # final rows: t r^2 + beta r^2 + sum w D/s^2 <= r h
    FI=[];FJ=[];FV=[];FB=[]
    for k in range(1,N):
        r2=nodes[k]**2; FI+= [k-1,k-1];FJ+=[0,1];FV+=[1.,1.]
        for s,sd in ((0,np.ones(nT)),(1,T[:,1]**2),(2,T[:,0]**2)):
            FI+=[k-1]*nT;FJ+=[idx(T_,s,k) for T_ in range(nT)];FV+=list(T[:,2]/sd/r2)
        FB.append(H[k]/nodes[k])
    AF=sp.csr_matrix((FV,(FI,FJ)),shape=(N-1,nv))
    cc=np.zeros(nv);cc[0]=-1
    bd=[(None,None),(0,20)]+[(0,None)]*nG+[(0,None)]*ND
    for it in range(rounds):
        t0=time.time()
        A=sp.vstack([AF,sp.csr_matrix((V,(I,J)),shape=(nr,nv))]).tocsr()
        res=linprog(cc,A_ub=A,b_ub=np.r_[FB,B],bounds=bd,method='highs-ipm' if it<rounds else 'highs')
        if res.x is None: print('fail',res.message); return None
        x=res.x; gam=(GC@x[2:2+nG]-x[1]*GS) if nG else np.zeros(nT)
        Dn=np.zeros((nT,3,N)); Dn[:,:,1:]=x[2+nG:].reshape(nT,3,nd)
        worst=0; cnt=0; pen=0
        for T_ in range(nT):
            base=K[:,T_]@W+gam[T_]*abc; d=Dn[T_,0][a]+Dn[T_,1][b]+Dn[T_,2][c]
            vp=np.where(okp,base-d,-9); vm=np.where(okm,-base-d,-9)
            sc=T[T_,2]
            pen+=sc*max(vp.max(),vm.max(),0)
            for v_,e in ((vp,1),(vm,-1)):
                i=np.argsort(-v_)[:6]
                for m in i:
                    if v_[m]*sc>1e-7*0+1e-6*0+tol*1e-2*0+1e-9 and v_[m]>1e-6: add(T_,m,e); cnt+=1
        if log: print('  it %d rows %d t %.5f R>=%.4f beta %.4f viol %.2e added %d %.0fs'%(it,nr,x[0],.5/x[0],x[1],pen,cnt,time.time()-t0),flush=True)
        if cnt==0 or pen<tol: break
    return .5/x[0],x,dict(T=T,gam=gam,D=Dn,K=K,nodes=nodes,GC=GC)
if __name__=='__main__':
    # normalisation check with Gaussian F=e^{-k^2/2}: C/E should be .5588 and int form
    T=tri_grid(200,200); g=geom(T[:,0],T[:,1]); S2=1+T[:,0]**2+T[:,1]**2
    C=sum(T[:,2]*sum(3*c*w for c,t,w in g)/S2); print('gauss C/E %.5f (.5588)'%(C/.5))
    h1=np.array([.873]); h7=np.array([1.296,.303,-.181,-.197]); h3=np.array([1.084,.195])
    n,mq,LG,SG,ns=[float(x) for x in sys.argv[1:6]]
    for nm,h,G in (('h1',h1,True),('h3',h3,True),('h7',h7,True),('h7',h7,False)):
        o=solve(h,int(n),int(mq),LG=int(LG),SG=SG,nsg=int(ns),G=G,log=True); print(nm,'G',G,'R_X scalar relax = %.4f'%o[0],flush=True)
