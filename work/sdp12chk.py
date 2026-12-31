import numpy as np
from words3 import red
def state_vec(pr,Ff,zmax=9.,nz=120):
    x,w0=np.polynomial.legendre.leggauss(nz); z0=zmax*(x+1)/2; w1=w0*zmax/2*z0; E=np.sum(w1*Ff(z0)**2); y=np.zeros(pr.N); o=0
    for c in pr.classes:
        oo=0; Y=np.zeros((c.nT,c.W3))
        for P in c.patches:
            pp=np.maximum(P.qp,1e-3); nq=len(pp); hi=np.minimum(np.where(pp<.9,zmax/pp,zmax*1.0001),zmax*200)
            z=np.concatenate([z0*np.ones((nq,1)),zmax+(hi-zmax)[:,None]*(x+1)/2],1); w=np.concatenate([w0*zmax/2*z0*np.ones((nq,1)),(hi-zmax)[:,None]/2*w0*(zmax+(hi-zmax)[:,None]*(x+1)/2)],1)
            a=Ff(z); cc=Ff(P.qp[:,None]*z); b=Ff(P.qq[:,None]*z); L='ABCD' if c.four else 'ABC'; n=len(L); g=np.zeros(z.shape+(n,n))
            for i in range(n): g[...,i,i]=1
            S={'AB':a,'CD':a,'AC':cc,'BD':cc,'BC':b,'AD':b}
            for k,v in S.items():
                if set(k)<=set(L): i,j=L.index(k[0]),L.index(k[1]); g[...,i,j]=g[...,j,i]=v
            R=[]
            for i in range(n): M=np.zeros_like(g); M[...,i,:]=g[...,i,:]; R.append(np.eye(n)-2*M)
            cache={}
            def prod(wd):
                if wd not in cache: cache[wd]=R[L.index(wd[0])] if len(wd)==1 else prod(wd[:-1])@R[L.index(wd[-1])]
                return cache[wd]
            for q,i in enumerate(c.tri):
                wd=c.names[i]; tr=np.trace(prod(wd),axis1=-2,axis2=-1)-n
                for S_ in (['AC','BD'] if c.grouped else L):
                    ws=red(''.join(h for h in wd if h in S_))
                    if ws: tr=tr-(np.trace(prod(ws),axis1=-2,axis2=-1)-n)
                val=np.sum(tr/4*w,1)/E*P.qw; np.add.at(Y[:,q],oo+P.qi.ravel(),(P.ql*val[:,None]).ravel())
            oo+=P.n
        y[o:o+c.nT*c.W3]=(Y*c.scale[:,None]).ravel(); o+=c.nT*c.W3
    r=np.clip(Ff(z0),-1,1)
    for l in range(1,pr.Lp+1): y[pr.ny+l-1]=np.sum(w1*.5*(np.cos(2*l*np.arccos(r))-(-1)**l))/E
    y[-1]=1.; return y
import sdp11chk; sdp11chk.state_vec=state_vec; check=sdp11chk.check
