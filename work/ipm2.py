# Structured IPM, compressed global rows. min c.y s.t. local Gram blocks PSD, global blocks PSD, M_1=1.
# class c: nT,W3,We,F,pf(nT,np),CVb(nbeta,We); global rows: concatenated R rows; per class c.kap[beta]=(rows, kappa(len(rows),nT)); tail (R,Lp+1)
import numpy as np, time, scipy.sparse as sps, scipy.linalg as sl
sym=lambda A:.5*(A+np.swapaxes(A,-1,-2))
def solve(classes,Lp,blocks,Ed,tail,cobj=None,it=90,tol=2e-5,log=True,s0=1e2,x0=1.,tmax=1e9,reg=1e-14,state=None,fixlam=False,ck=None):
    """blocks: list of (key,row offset). Returns y,X,S. unknown y=[y_class...,M_1..M_Lp,lam]"""
    off=[];ny=0
    for c in classes: off.append(ny); ny+=c.nT*c.W3; c.Fsp=[sps.csr_matrix(f.reshape(len(f),-1)) for f in c.F]; c.np_=c.pf.shape[1]
    N=ny+Lp+1; Rt=len(tail) if tail is not None else 0; keys=[];pos={}
    for q,(k,o) in enumerate(blocks):
        if k not in pos: pos[k]=[]; keys.append(k)
        pos[k].append(o)
    rowsof={k:np.array([np.arange(o,o+len(Ed[k])) for o in pos[k]]) for k in keys} # cnt,R
    c0=np.zeros(N); 
    if cobj is None: c0[-1]=1
    else: c0[:]=cobj
    y=np.zeros(N); y[ny]=1.; y[-1]=0. if fixlam else 1.
    free=np.arange(ny+1,ny+Lp) if fixlam else np.r_[np.arange(ny+1,ny+Lp),N-1]; nm=len(free); fb=free-ny
    pfE=[]
    for c in classes:
        P=np.zeros((c.nT,c.np_*Lp,Lp))
        for s in range(c.np_):
            for l in range(Lp): P[:,s*Lp+l,l]=c.pf[:,s]
        pfE.append(P)
    def ext(ci,v):
        c=classes[ci];o=off[ci]; return np.concatenate([v[o:o+c.nT*c.W3].reshape(c.nT,c.W3),np.einsum('tel,l->te',pfE[ci],v[ny:ny+Lp])],1)
    def Sof(v):
        L=[]; val=tail@v[ny:] if Rt else None
        for ci,c in enumerate(classes):
            Y=ext(ci,v); L+=[(sf.T@Y.T).T.reshape(c.nT,f.shape[1],f.shape[1]) for f,sf in zip(c.F,c.Fsp)]
            if Rt:
                Zb=Y@c.CVb.T
                for b,(r,k) in enumerate(c.kap):
                    if len(r): val[r]+=k@Zb[:,b]
        return L+[np.einsum('kr,rij->kij',val[rowsof[k]],Ed[k],optimize=True) for k in keys]
    nl=sum(len(c.F) for c in classes); dims=[(c.nT,f.shape[1]) for c in classes for f in c.F]+[(len(pos[k]),Ed[k].shape[1]) for k in keys]
    def adjoint(A):
        r=np.zeros(N); w=np.zeros(Rt); q=nl
        for k in keys: w[rowsof[k]]=np.einsum('rij,kij->kr',Ed[k],A[q],optimize=True); q+=1
        q=0
        for ci,c in enumerate(classes):
            L=0
            for sf in c.Fsp: L=L+(sf@A[q].reshape(c.nT,-1).T).T; q+=1
            if Rt:
                Z=np.zeros((c.nT,len(c.CVb)))
                for b,(rr,k) in enumerate(c.kap):
                    if len(rr): Z[:,b]=w[rr]@k
                L=L+Z@c.CVb
            r[off[ci]:off[ci]+c.nT*c.W3]=L[:,:c.W3].ravel(); r[ny:ny+Lp]+=np.einsum('tel,te->l',pfE[ci],L[:,c.W3:])
        if Rt: r[ny:]+=w@tail
        return r
    mask=np.zeros(N,bool); mask[:ny]=True; mask[free]=True; ntot=sum(a*b for a,b in dims)
    if state is None:
        S=[np.broadcast_to(np.eye(b)*s0,(a,b,b)).copy() for a,b in dims]; X=[np.broadcast_to(np.eye(b)*x0,(a,b,b)).copy() for a,b in dims]
    else: y,S,X=state[0].copy(),[s.copy() for s in state[1]],[x.copy() for x in state[2]]
    def steplen(S,D):
        out=1.; CH=4000
        for a in range(0,len(S),CH):
            s=S[a:a+CH]
            try: L=np.linalg.cholesky(s)
            except np.linalg.LinAlgError:
                d=np.einsum('...ii->...i',s); s=s+1e-13*np.einsum('...i,ij->...ij',d,np.eye(s.shape[-1]))
                try: L=np.linalg.cholesky(s)
                except np.linalg.LinAlgError: return 0.
            Li=np.linalg.inv(L); mn=np.linalg.eigvalsh(sym(Li@D[a:a+CH]@np.swapaxes(Li,-1,-2))).min(); out=min(out,1. if mn>=0 else -1/mn)
        return out
    t0=time.time(); dobj=0
    for k_ in range(it):
        Fy=Sof(y); R=[s-f for s,f in zip(S,Fy)]; a=adjoint(X); rd=c0-a; rd[~mask]=0
        gap=sum(np.sum(x*s) for x,s in zip(X,S)); mu=gap/ntot; pinf=np.sqrt(sum(np.sum(r**2) for r in R)); dinf=np.linalg.norm(rd); pobj=c0@y; dobj=c0[ny]-a[ny]
        if log and (k_%5==0 or gap<tol): print('  %2d prim %.6f dual %.6f R %.5f/%.5f gap %.1e pinf %.1e dinf %.1e %.0fs'%(k_,pobj,dobj,.5/pobj if pobj>0 else np.inf,.5/dobj if dobj>0 else np.inf,gap,pinf,dinf,time.time()-t0),flush=True)
        if gap<tol and pinf<1e-5 and dinf<1e-4: break
        if time.time()-t0>tmax: break
        Si=[np.linalg.inv(s) for s in S]
        Hmm=np.zeros((Lp,Lp)); 
        if Rt:
            LK=[]
            for qi,k in enumerate(keys):
                E=Ed[k]; Rk=len(E); d=E.shape[1]; Es=sps.csr_matrix(E.reshape(Rk,-1)); q=nl+qi
                XES=np.einsum('kij,rjl,klm->krim',X[q],E,Si[q],optimize=True); K=sym((Es@XES.transpose(2,3,0,1).reshape(d*d,-1)).reshape(Rk,len(X[q]),Rk).transpose(1,2,0))
                K=K+1e-15*np.einsum('ki,ij->kij',np.einsum('kii->ki',K),np.eye(Rk)); LK.append(np.linalg.cholesky(K))
            Pm=np.zeros((Rt,Rt)); Hrm=tail[:,fb].copy()
        q=0; fac=[]
        for ci,c in enumerate(classes):
            We,W3,nT=c.We,c.W3,c.nT; Mh=np.zeros((nT,We,We))
            for f,sf in zip(c.F,c.Fsp):
                n=f.shape[1]; CH=max(1,int(3e7/(We*n*n))); fr=f.transpose(1,0,2).reshape(n,We*n)
                for a_ in range(0,nT,CH):
                    x=X[q][a_:a_+CH]; tt=len(x); XF=(x.reshape(tt*n,n)@fr).reshape(tt,n,We,n).transpose(0,2,1,3)
                    XFS=XF.reshape(tt,We*n,n)@Si[q][a_:a_+CH]; Mh[a_:a_+CH]+=(sf@XFS.reshape(tt*We,n*n).T).T.reshape(tt,We,We)
                q+=1
            Mh=sym(Mh); D=Mh[:,:W3,:W3]; D=D+reg*np.einsum('ti,ij->tij',np.einsum('tii->ti',D),np.eye(W3)); Lf=np.linalg.cholesky(D)
            Bt=np.einsum('twe,tel->twl',Mh[:,:W3,W3:],pfE[ci],optimize=True); Hmm+=np.einsum('tea,tef,tfb->ab',pfE[ci],Mh[:,W3:,W3:],pfE[ci],optimize=True)
            nbt=len(c.CVb) if Rt else 0
            RH=np.concatenate([Bt[:,:,1:],np.broadcast_to(c.CVb[:,:W3].T,(nT,W3,nbt))],2) if Rt else Bt[:,:,1:]
            Z=np.linalg.solve(Lf,RH); Q=np.swapaxes(Z,1,2)@Z; m1=Lp-1
            Hmm[1:,1:]-=Q[:,:m1,:m1].sum(0)
            if Rt:
                pb=np.einsum('be,tel->tbl',c.CVb[:,W3:],pfE[ci],optimize=True)[:,:,1:]-Q[:,m1:,:m1]  # nT,beta,m
                for b,(r,k) in enumerate(c.kap):
                    if len(r)==0: continue
                    Hrm[r,:m1]+=k@pb[:,b,:]
                    for b2 in range(b+1):
                        r2,k2=c.kap[b2]
                        if len(r2)==0: continue
                        t=(k*Q[:,m1+b,m1+b2])@k2.T; Pm[np.ix_(r,r2)]+=t
                        if b2!=b: Pm[np.ix_(r2,r)]+=t.T
            fac.append((Lf,Z)); del Mh
        H=np.zeros((nm+Rt,nm+Rt)); H[:Lp-1,:Lp-1]=Hmm[1:,1:]
        if Rt:
            for k,L in zip(keys,LK):
                ro=rowsof[k]
                for i in range(len(ro)): Pm[ro[i]]=L[i].T@Pm[ro[i]]; Hrm[ro[i]]=L[i].T@Hrm[ro[i]]
            for k,L in zip(keys,LK):
                ro=rowsof[k]
                for i in range(len(ro)): Pm[:,ro[i]]=Pm[:,ro[i]]@L[i]
            H[nm:,nm:]=-np.eye(Rt)-sym(Pm); H[nm:,:nm]=Hrm; H[:nm,nm:]=Hrm.T
        lu=sl.lu_factor(H)
        def LKT(v,tr):
            o=np.empty_like(v)
            for k,L in zip(keys,LK):
                ro=rowsof[k]
                for i in range(len(ro)): o[ro[i]]=(L[i].T if tr else L[i])@v[ro[i]]
            return o
        def msolve(r):
            rb=r[free].copy(); rg=np.zeros(Rt); zs=[]
            for ci,(c,(Lf,Z)) in enumerate(zip(classes,fac)):
                z=np.linalg.solve(Lf,r[off[ci]:off[ci]+c.nT*c.W3].reshape(c.nT,c.W3,1)); zs.append(z); zz=(np.swapaxes(Z,1,2)@z)[:,:,0]; rb[:Lp-1]-=zz[:,:Lp-1].sum(0)
                if Rt:
                    for b,(rr,k) in enumerate(c.kap):
                        if len(rr): rg[rr]-=k@zz[:,Lp-1+b]
            u=sl.lu_solve(lu,np.r_[rb,LKT(rg,True)] if Rt else rb); out=np.zeros(N); out[free]=u[:nm]; ug=LKT(u[nm:],False) if Rt else None
            for ci,(c,(Lf,Z),z) in enumerate(zip(classes,fac,zs)):
                co=np.zeros((c.nT,Z.shape[2])); co[:,:Lp-1]=u[:Lp-1]
                if Rt:
                    for b,(rr,k) in enumerate(c.kap):
                        if len(rr): co[:,Lp-1+b]=ug[rr]@k
                out[off[ci]:off[ci]+c.nT*c.W3]=np.linalg.solve(np.swapaxes(Lf,1,2),z-Z@co[:,:,None])[:,:,0].ravel()
            return out
        def Mv(v): z=adjoint([sym(x@f@si) for x,f,si in zip(X,Sof(v),Si)]); z[~mask]=0; return z
        def direction(muT,corr=None):
            A=[muT*si+sym(x@r@si) for x,si,r in zip(X,Si,R)]
            if corr: Cc=[sym(dx@ds@si) for dx,ds,si in zip(corr[0],corr[1],Si)]; A=[a-c for a,c in zip(A,Cc)]
            r=adjoint(A)-c0; r[~mask]=0; dy=msolve(r)
            for _ in range(2): dy=dy+msolve(r-Mv(dy))
            dS=[f-r for f,r in zip(Sof(dy),R)]; dX=[muT*si-x-sym(x@ds@si) for x,ds,si in zip(X,dS,Si)]
            if corr: dX=[a-c for a,c in zip(dX,Cc)]
            return dy,dS,dX
        dy,dS,dX=direction(0.); ap=min(map(steplen,S,dS)); ad=min(map(steplen,X,dX))
        g2=sum(np.sum((x+ad*dx)*(s+ap*ds)) for x,dx,s,ds in zip(X,dX,S,dS)); sig=min(max((g2/gap)**2,1e-3),1.) if g2>0 else .1
        if min(ap,ad)<.1: sig=max(sig,.5)
        dy,dS,dX=direction(sig*mu,(dX,dS)); sp=list(map(steplen,S,dS)); sd=list(map(steplen,X,dX)); ap=.95*min(sp); ad=.95*min(sd)
        if log=='v': print('    %d ap %.3f (blk %d) ad %.3f (blk %d) sig %.1e'%(k_,ap,int(np.argmin(sp)),ad,int(np.argmin(sd)),sig),flush=True)
        y=y+ap*dy; S=[s+ap*d for s,d in zip(S,dS)]; X=[x+ad*d for x,d in zip(X,dX)]; del dS,dX
        X=[x+1e-15*np.einsum('kii,ij->kij',x,np.eye(x.shape[1])) for x in X]
        if max(ap,ad)<1e-4 or (ad<1e-6 and gap<1e-3): print('stall',ap,ad); break
    return dict(iters=k_,prim=c0@y,dual=dobj,y=y,X=X,S=S,gap=gap,pinf=pinf,dinf=dinf,keys=keys,pos=pos,nl=nl)
