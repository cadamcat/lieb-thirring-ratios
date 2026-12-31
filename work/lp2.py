import numpy as np, sys
from scipy.optimize import linprog
from scipy.special import eval_gegenbauer, eval_legendre, loggamma, gammaln
def zonal(l,d,c):
    if d==3: return eval_legendre(l,c)
    a=(d-2)/2; return eval_gegenbauer(l,a,c)/eval_gegenbauer(l,a,1.0)
def dimh(l,d):
    if l==0: return 1.0
    return (2*l+d-2)/(l)*np.exp(gammaln(l+d-2)-gammaln(l)-gammaln(d-1)) if d>2 else 2.0
def pls(l,s,d):
    S=2*np.pi**(d/2)/np.exp(gammaln(d/2))
    m=np.pi**(d/2)*np.exp(gammaln(d/2-1))*np.exp(2*np.real(loggamma((l+1+1j*s)/2)-loggamma((l+d-1+1j*s)/2)))
    return m*dimh(l,d)/S/(2*np.pi)
def shapes(n):
    out=[]
    for i in range(1,n+1):
        a=(i/n)**1.5; lo=max(a,1-a)
        for j in range(n+1):
            b=lo+(1-lo)*(j/n); out.append((a*a,b*b,1.0))
    return np.unique(np.array(out),axis=0)
def run(d,n=20,L=12,S=12.0,ns=25,eps=1e-2,Kfun=None,verbose=True):
    A,B,C=shapes(n).T
    R=(2*(A*B+B*C+C*A)-A**2-B**2-C**2)/(A*B*C)
    wt=np.sqrt(A*B)
    s=np.linspace(0,S,ns); ds=s[1]-s[0]
    vert=[(A,B,C),(B,C,A),(C,A,B)]
    def cyc(fn):
        v=0
        for O,X,Y in vert:
            c=np.clip((X+Y-O)/(2*np.sqrt(X*Y)),-1,1); t=0.5*np.log(X/Y); v=v+fn(c,t)/np.sqrt(X*Y)
        return v*wt
    cols=[];lb=[];names=[]
    for l in range(L+1):
        if l%2: cols.append(cyc(lambda c,t: zonal(l,d,c))); lb.append(0.0); names.append(('atom',l))
        for j,si in enumerate(s):
            g=lambda c,t: zonal(l,d,c)*(ds*np.sinc(ds*t/(2*np.pi))**2*np.cos(si*t)*(1 if j==0 else 2))
            cols.append(cyc(g)); lb.append(pls(l,si,d)/3); names.append((l,round(si,2)))
    M=np.array(cols).T; lb=np.array(lb); nv=len(lb)
    # b_j = -kappa*lb_j + a_j, a>=0 : M a - kappa M lb = -R*wt + e
    c=np.zeros(nv+1); c[-1]=1
    G=np.hstack([M,-(M@lb)[:,None]]); b=-R*wt
    res=linprog(c,A_ub=np.vstack([G,-G]),b_ub=np.concatenate([b+eps,-b+eps]),bounds=[(0,None)]*(nv+1),method='highs')
    if res.x is None: print(d,L,S,eps,'infeasible');return None
    a=res.x[:-1]; at=[(names[i][1],round(a[i],4)) for i in range(nv) if names[i][0]=='atom' and a[i]>1e-6]
    print('d=%g L=%d S=%g ns=%d eps=%g kappa*=%.4f R_X=%.4f atoms %s'%(d,L,S,ns,eps,res.x[-1],res.x[-1]*d/(3*(d-2)),at),flush=True)
    return res
if __name__=='__main__':
    # check p_l(s) normalisation against 1/(2cosh t-2c)
    t,c=0.9,0.3; 
    for d in (3,5):
        ss=np.linspace(-60,60,6001); print('norm check',sum(zonal(l,d,c)*np.trapezoid(pls(l,ss,d)*np.cos(ss*t),ss) for l in range(40)),1/(2*np.cosh(t)-2*c))
    for d in (3,4,6,10,30):
        for eps in (3e-2,1e-2): run(d,eps=eps)
