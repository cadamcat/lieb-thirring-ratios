# sdp12 with the node classes split into chunks (Schur blocks of one chunk at a time): same problem, same checkpoint format, less memory
import os,sys,time,numpy as np; from sdp12 import *; from sdp8 import Cls
def split(classes,CH):
    parts=[]
    for c in classes:
        for a in range(0,c.nT,CH):
            q=Cls(); q.W3,q.We,q.F,q.CVb=c.W3,c.We,c.F,c.CVb; q.pf=c.pf[a:a+CH]; q.nT=len(q.pf); q.kap=[(r,k[:,a:a+CH]) for r,k in c.kap]; q.parent=c; q.a=a; parts.append(q)
    return parts
def conv(L,classes,parts,fwd):   # block lists: class order <-> chunk order ; global blocks at the end
    nc=sum(len(c.F) for c in classes); np_=sum(len(q.F) for q in parts); out=[]; o={}; z=0
    for c in classes: o[id(c)]=z; z+=len(c.F)
    if fwd:
        for q in parts: out+= [L[o[id(q.parent)]+b][q.a:q.a+q.nT] for b in range(len(q.F))]
        return out+list(L[nc:])
    p={}; z=0
    for q in parts: p.setdefault(id(q.parent),[]).append(z); z+=len(q.F)
    for c in classes: out+=[np.concatenate([L[i+b] for i in p[id(c)]]) for b in range(len(c.F))]
    return out+list(L[np_:])
if __name__=='__main__':
    a=sys.argv; m,I,Lw,alt=map(int,a[1:5]); LG=int(a[5]); als=eval('['+a[6]+']'); mm=eval('dict('+a[7]+')'); t0=time.time(); ex=altwords(alt) if alt>Lw else None
    pr=build(m,I,Lw,mesh(**mm),LG,als,extra=ex); parts=split(pr.classes,int(os.environ.get('CHUNK','60')))
    print('nodes',[c.nT for c in pr.classes],'W3',[c.W3 for c in pr.classes],'chunks',len(parts),'Rt',pr.Rt,'build %.0fs'%(time.time()-t0),flush=True)
    ck=[x[3:] for x in a if x.startswith('ck=')]; tm=float(([x[5:] for x in a if x.startswith('tmax=')]+['1e9'])[0]); st=None
    if ck and os.path.exists(ck[0]):
        Q=np.load(ck[0]); n=int(Q['n']); st=(Q['y'],conv([Q['S%d'%i] for i in range(n)],pr.classes,parts,True),conv([Q['X%d'%i] for i in range(n)],pr.classes,parts,True)); print('resumed',ck[0],flush=True)
    o=solve(parts,pr.Lp,pr.blocks,pr.Ed,pr.tail,log='log' in a,state=st,tmax=tm-(time.time()-t0)); o['S']=conv(o['S'],pr.classes,parts,False); o['X']=conv(o['X'],pr.classes,parts,False)
    if ck: np.savez(ck[0]+'.tmp.npz',n=len(o['S']),y=o['y'],**{'S%d'%i:x for i,x in enumerate(o['S'])},**{'X%d'%i:x for i,x in enumerate(o['X'])}); os.replace(ck[0]+'.tmp.npz',ck[0])
    if ck and o['gap']>float(os.environ.get('COARSEGAP','1e-3')): print('not converged, checkpoint written: gap %.1e'%o['gap'],flush=True); sys.exit(3)
    fn=[x for x in a if x.endswith('.npz') and not x.startswith('ck=')]
    if fn: save_cert(pr,o,fn[0],Lw,ex,0,None)
    print(' '.join(a[1:]),'R_X = %.5f (dual %.5f) gap %.1e dinf %.1e it %d %.0fs'%(.5/o['prim'],.5/o['dual'],o['gap'],o['dinf'],o['iters'],time.time()-t0),flush=True)
