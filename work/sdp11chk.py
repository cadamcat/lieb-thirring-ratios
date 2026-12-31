import numpy as np
from sdp8 import state_vec
def check(pr,f,z):
    y=state_vec(pr,f,z); o=0; val=pr.tail@y[pr.ny:]; ml=[]
    for c in pr.classes:
        Y=np.zeros((c.nT,c.We)); Y[:,:c.W3]=y[o:o+c.nT*c.W3].reshape(c.nT,c.W3); o+=c.nT*c.W3
        for s in range(len(c.sides)): Y[:,c.W3+s*pr.Lp:c.W3+(s+1)*pr.Lp]=c.pf[:,s:s+1]*y[pr.ny:pr.ny+pr.Lp]
        ml.append(min(np.linalg.eigvalsh(np.einsum('tw,wij->tij',Y,F,optimize=True)).min() for F in c.F)); Zb=Y@c.CVb.T
        for b,(r,k) in enumerate(c.kap):
            if len(r): val[r]+=k@Zb[:,b]
    ev=[]; I=pr.I
    for (k,o_),nm in zip(pr.blocks,pr.gname):
        M=np.einsum('r,rij->ij',val[o_:o_+len(pr.Ed[k])],pr.Ed[k])
        if k[0]=='S' and (nm[0]!='rest' or nm[2]==0): z_=getattr(pr,'fsz',{}).get(nm[1],I); M=M[z_:,z_:]
        ev.append(np.linalg.eigvalsh(M).min())
    M=np.einsum('r,rij->ij',val[:len(pr.Ed['cost'])],pr.Ed['cost']); lam=M[0,1:]@np.linalg.solve(M[1:,1:],M[0,1:]); i=np.argsort(ev[1:])[:5]+1
    print('local min',['%.1e'%v for v in ml],'global worst',[(pr.gname[k],'%.1e'%ev[k]) for k in i],'state R=%.5f'%(.5/lam),flush=True)
