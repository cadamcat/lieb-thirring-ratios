# Structured IPM, compressed global rows. min c.y s.t. local Gram blocks PSD, global blocks PSD, M_1=1.
# class c: nT,W3,We,F,pf(nT,np),CVb(nbeta,We); global rows: concatenated R rows; per class c.kap[beta]=(rows, kappa(len(rows),nT)); tail (R,Lp+1)
import os, numpy as np, time, scipy.sparse as sps, scipy.linalg as sl
sym=lambda A:.5*(A+np.swapaxes(A,-1,-2))
from scipy.linalg.lapack import dtrtrs
from scipy.linalg.lapack import dtrttf, dtfsm
PACK=int(os.environ.get('PACK','0'))      # 1: keep the node factors in packed (RFP) storage, half the memory
def trs(L,B,tr=False):
    if isinstance(L,list):
        out=np.empty(np.broadcast_shapes(B.shape,(len(L),)+B.shape[1:]))
        for t in range(len(L)): out[t]=dtfsm(1.,L[t],B[t] if B.shape[0]>1 else B[0],uplo='L',trans='T' if tr else 'N')
        return out
    out=np.empty(np.broadcast_shapes(B.shape,(L.shape[0],)+B.shape[1:]))
    for t in range(len(L)): out[t]=dtrtrs(L[t].T,B[t] if B.shape[0]>1 else B[0],lower=0,trans=0 if tr else 1)[0]
    return out
import ctypes,os
try:
    _lib=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libschur.dylib' if os.uname().sysname=='Darwin' else 'libschur.so'))
except OSError: _lib=None
NTH=int(os.environ.get('SCHUR_THREADS','2'))
def schurC(X,Si,F,M):
    e,i,j=np.nonzero(F); v=F[e,i,j]; p=lambda a: a.ctypes.data_as(ctypes.c_void_p); X=np.ascontiguousarray(X); Si=np.ascontiguousarray(Si); e,i,j=[np.ascontiguousarray(z,dtype=np.int32) for z in (e,i,j)]; v=np.ascontiguousarray(v)
    _lib.schur(X.shape[0],X.shape[1],F.shape[0],len(v),p(X),p(Si),p(e),p(i),p(j),p(v),p(M),NTH)
def jchol(K):
    d=np.einsum('kii->ki',K)[:,:,None]*np.eye(K.shape[1])
    for e in (0,1e-14,1e-13,1e-12,1e-11,1e-10):
        try: return np.linalg.cholesky(K+e*d)
        except np.linalg.LinAlgError: pass
    raise np.linalg.LinAlgError('K')
def floor_(x,fl=1e-11):   # keep the unit-diagonal scaling of every matrix above fl (repairs rounding)
    d=np.sqrt(np.maximum(np.einsum('kii->ki',x),1e-300)); e=np.linalg.eigvalsh(x/(d[:,:,None]*d[:,None,:]))[:,0]; b=np.flatnonzero(e<fl)
    if len(b): x=x.copy(); x[b]+=(fl-e[b])[:,None,None]*(d[b]**2)[:,:,None]*np.eye(x.shape[1])
    return x
def solve(classes,Lp,blocks,Ed,tail,cobj=None,it=90,tol=2e-5,log=True,s0=1e2,x0=1.,tmax=1e9,reg=1e-14,state=None,fixlam=False,ck=None):
    """blocks: list of (key,row offset). Returns y,X,S. unknown y=[y_class...,M_1..M_Lp,lam]"""
    off=[];ny=0
    for c in classes:
        c.grp=[]; seen={}
        for b,(r,k) in enumerate(getattr(c,'kap',[]) or []):
            if len(r)==0: continue
            key=r.tobytes()
            if key not in seen: seen[key]=len(c.grp); c.grp.append([r,[],[]])
            g=c.grp[seen[key]]; g[1].append(b); g[2].append(k)
        c.grp=[(r,np.array(bs),np.stack(ks,2)) for r,bs,ks in c.grp]   # rows, betas, kappa (rows,nT,len(bs))
    for c in classes: off.append(ny); ny+=c.nT*c.W3; c.Fsp=[sps.csr_matrix(f.reshape(len(f),-1)) for f in c.F]; c.np_=c.pf.shape[1]
    Rt=len(tail) if tail is not None else 0; nx=(tail.shape[1]-Lp-1) if Rt else 0; N=ny+Lp+nx+1; keys=[];pos={}
    for q,(k,o) in enumerate(blocks):
        if k not in pos: pos[k]=[]; keys.append(k)
        pos[k].append(o)
    rowsof={k:np.array([np.arange(o,o+len(Ed[k])) for o in pos[k]]) for k in keys} # cnt,R
    c0=np.zeros(N); 
    if cobj is None: c0[-1]=1
    else: c0[:]=cobj
    y=np.zeros(N); y[ny]=1.; y[-1]=0. if fixlam else 1.
    free=np.arange(ny+1,ny+Lp) if fixlam else np.arange(ny+1,N); nm=len(free); fb=free-ny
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
    else: y,S,X=state[0].copy(),[floor_(s) for s in state[1]],[floor_(x) for x in state[2]]
    def steplen(S,D):
        out=1.; CH=4000
        for a in range(0,len(S),CH):
            s=S[a:a+CH]; d=np.sqrt(np.maximum(np.einsum('...ii->...i',s),1e-300)); sc=1/(d[:,:,None]*d[:,None,:]); s=s*sc; E_=np.eye(s.shape[-1]); L=None     # unit diagonal before factorisation
            for e in (0,1e-15,1e-14,1e-13,1e-12,1e-11):
                try: L=np.linalg.cholesky(s+e*E_); break
                except np.linalg.LinAlgError: pass
            if L is None: return 0.
            Li=np.linalg.inv(L); mn=np.linalg.eigvalsh(sym(Li@(D[a:a+CH]*sc)@np.swapaxes(Li,-1,-2))).min(); out=min(out,1. if mn>=0 else -1/mn)
        return out
    t0=time.time(); dobj=0; best=None
    for k_ in range(it):
        Fy=Sof(y); R=[s-f for s,f in zip(S,Fy)]; del Fy; a=adjoint(X); rd=c0-a; rd[~mask]=0
        gap=sum(np.sum(x*s) for x,s in zip(X,S)); mu=gap/ntot; pinf=np.sqrt(sum(np.sum(r**2) for r in R)); dinf=np.linalg.norm(rd); pobj=c0@y; dobj=c0[ny]-a[ny]
        if log and (k_%5==0 or gap<tol): print('  %2d prim %.6f dual %.6f R %.5f/%.5f gap %.1e pinf %.1e dinf %.1e %.0fs'%(k_,pobj,dobj,.5/pobj if pobj>0 else np.inf,.5/dobj if dobj>0 else np.inf,gap,pinf,dinf,time.time()-t0),flush=True)
        merit=gap+100*dinf
        if k_>5 and gap<1e-2 and (best is None or merit<best[0]): best=(merit,k_,y,X,S,gap,pinf,dinf,dobj)
        if gap<tol and pinf<1e-5 and dinf<1e-6: break
        if best is not None and gap<1e-3 and k_-best[1]>=4: break
        if time.time()-t0>tmax: best=None; break
        Si=[np.linalg.inv(s) for s in S]
        Hmm=np.zeros((Lp,Lp)); 
        if Rt:
            LK=[]
            for qi,k in enumerate(keys):
                E=Ed[k]; Rk=len(E); d=E.shape[1]; Es=sps.csr_matrix(E.reshape(Rk,-1)); q=nl+qi
                XES=np.einsum('kij,rjl,klm->krim',X[q],E,Si[q],optimize=True); K=sym((Es@XES.transpose(2,3,0,1).reshape(d*d,-1)).reshape(Rk,len(X[q]),Rk).transpose(1,2,0))
                K=K+1e-15*np.einsum('ki,ij->kij',np.einsum('kii->ki',K),np.eye(Rk)); LK.append(jchol(K))
            Pm=np.zeros((Rt,Rt)); Hrm=tail[:,fb].copy()
        q=0; fac=[]
        for ci,c in enumerate(classes):
            We,W3,nT=c.We,c.W3,c.nT; Mh=np.zeros((nT,We,We))
            for f,sf in zip(c.F,c.Fsp):
                if _lib is not None: schurC(X[q],Si[q],f,Mh); q+=1; continue
                n=f.shape[1]; CH=max(1,int(3e7/(We*n*n))); fr=f.transpose(1,0,2).reshape(n,We*n)
                for a_ in range(0,nT,CH):
                    x=X[q][a_:a_+CH]; tt=len(x); XF=(x.reshape(tt*n,n)@fr).reshape(tt,n,We,n).transpose(0,2,1,3)
                    XFS=XF.reshape(tt,We*n,n)@Si[q][a_:a_+CH]; Mh[a_:a_+CH]+=(sf@XFS.reshape(tt*We,n*n).T).T.reshape(tt,We,We)
                q+=1
            
            if PACK:
                Lf=[]
                for t in range(nT): h=.5*(Mh[t]+Mh[t].T); Mh[t]=h; d=h[:W3,:W3].copy(); d[np.arange(W3),np.arange(W3)]*=1+reg; l_=np.linalg.cholesky(d); Lf.append(dtrttf(l_,uplo='L')[0]); del d,l_
            else: Mh=sym(Mh); D=Mh[:,:W3,:W3]; D=D+reg*np.einsum('ti,ij->tij',np.einsum('tii->ti',D),np.eye(W3)); Lf=np.linalg.cholesky(D)
            Bt=np.einsum('twe,tel->twl',Mh[:,:W3,W3:],pfE[ci],optimize=True); Hmm+=np.einsum('tea,tef,tfb->ab',pfE[ci],Mh[:,W3:,W3:],pfE[ci],optimize=True)
            nbt=len(c.CVb) if Rt else 0
            RH=np.concatenate([Bt[:,:,1:],np.broadcast_to(c.CVb[:,:W3].T,(nT,W3,nbt))],2) if Rt else Bt[:,:,1:]
            Z=trs(Lf,RH); Q=np.swapaxes(Z,1,2)@Z; m1=Lp-1
            Hmm[1:,1:]-=Q[:,:m1,:m1].sum(0)
            if Rt:
                pb=np.einsum('be,tel->tbl',c.CVb[:,W3:],pfE[ci],optimize=True)[:,:,1:]-Q[:,m1:,:m1]  # nT,beta,m
                for g1,(r,bs,k) in enumerate(c.grp):
                    Hrm[r,:m1]+=np.tensordot(k,pb[:,bs,:],axes=([1,2],[0,1])); nr=len(r)
                    for g2 in range(g1+1):
                        r2,bs2,k2=c.grp[g2]; Qb=Q[:,m1+bs][:,:,m1+bs2]; kq=np.matmul(k.transpose(1,0,2),Qb).transpose(1,0,2).reshape(nr,-1)
                        t=kq@k2.reshape(len(r2),-1).T; Pm[np.ix_(r,r2)]+=t
                        if g2!=g1: Pm[np.ix_(r2,r)]+=t.T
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
                z=trs(Lf,r[off[ci]:off[ci]+c.nT*c.W3].reshape(c.nT,c.W3,1)); zs.append(z); zz=(np.swapaxes(Z,1,2)@z)[:,:,0]; rb[:Lp-1]-=zz[:,:Lp-1].sum(0)
                if Rt:
                    for b,(rr,k) in enumerate(c.kap):
                        if len(rr): rg[rr]-=k@zz[:,Lp-1+b]
            u=sl.lu_solve(lu,np.r_[rb,LKT(rg,True)] if Rt else rb); out=np.zeros(N); out[free]=u[:nm]; ug=LKT(u[nm:],False) if Rt else None
            for ci,(c,(Lf,Z),z) in enumerate(zip(classes,fac,zs)):
                co=np.zeros((c.nT,Z.shape[2])); co[:,:Lp-1]=u[:Lp-1]
                if Rt:
                    for b,(rr,k) in enumerate(c.kap):
                        if len(rr): co[:,Lp-1+b]=ug[rr]@k
                out[off[ci]:off[ci]+c.nT*c.W3]=trs(Lf,z-Z@co[:,:,None],True)[:,:,0].ravel()
            return out
        def Mv(v): z=adjoint([sym(x@f@si) for x,f,si in zip(X,Sof(v),Si)]); z[~mask]=0; return z
        def direction(muT,corr=None):
            A=[muT*si+sym(x@r@si) for x,si,r in zip(X,Si,R)]
            if corr: Cc=[sym(dx@ds@si) for dx,ds,si in zip(corr[0],corr[1],Si)]; corr[0].clear(); corr[1].clear(); A=[a-c for a,c in zip(A,Cc)]
            r=adjoint(A)-c0; del A; r[~mask]=0; dy=msolve(r)
            res=r-Mv(dy); nr=np.linalg.norm(res); 
            for _ in range(8):
                if nr<1e-13*np.linalg.norm(r)+1e-13: break
                d2=dy+msolve(res); r2=r-Mv(d2); n2=np.linalg.norm(r2)
                if n2>=nr*.9: break
                dy,res,nr=d2,r2,n2
            dS=[f-r for f,r in zip(Sof(dy),R)]; dX=[muT*si-x-sym(x@ds@si) for x,ds,si in zip(X,dS,Si)]
            if corr: dX=[a-c for a,c in zip(dX,Cc)]
            return dy,dS,dX
        dy,dS,dX=direction(0.); ap=min(map(steplen,S,dS)); ad=min(map(steplen,X,dX))
        g2=sum(np.sum((x+ad*dx)*(s+ap*ds)) for x,dx,s,ds in zip(X,dX,S,dS)); sig=min(max((g2/gap)**2,1e-3),1.) if g2>0 else .1
        if min(ap,ad)<.1: sig=max(sig,.5)
        if k_<int(os.environ.get('RECENTER','0')): sig=3.
        dy,dS,dX=direction(sig*mu,(dX,dS)); sp=list(map(steplen,S,dS)); sd=list(map(steplen,X,dX)); ap=.95*min(sp); ad=.95*min(sd)
        if log=='v': print('    %d ap %.3f (blk %d) ad %.3f (blk %d) sig %.1e'%(k_,ap,int(np.argmin(sp)),ad,int(np.argmin(sd)),sig),flush=True)
        y=y+ap*dy; S=[s+ap*d for s,d in zip(S,dS)]; X=[x+ad*d for x,d in zip(X,dX)]; del dS,dX
        X=[floor_(x) for x in X]; S=[floor_(x) for x in S]
        if max(ap,ad)<1e-4 or (ad<1e-6 and gap<1e-3): print('stall',ap,ad); break
    if best is not None: _,k_,y,X,S,gap,pinf,dinf,dobj=best
    return dict(iters=k_,prim=c0@y,dual=dobj,y=y,X=X,S=S,gap=gap,pinf=pinf,dinf=dinf,keys=keys,pos=pos,nl=nl)
