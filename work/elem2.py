import sys; sys.path.insert(0,'work'); import numpy as np
from math import *
c=24-12*sqrt(3)
# random test of Tr(A+Y)^3 <= Tr W^3 P + 3 Tr W^3 Q + (d0+c) Tr W Y^2, A=aPa, Y=aQa, W=a^2, 0<=Q<=d0 ; and minimisation of the slack ratio
rng=np.random.default_rng(1); worst=9; 
from scipy.optimize import minimize
def slack(z,n,r,cc,d0):
    M=z[:n*n].reshape(n,n); a=np.linalg.eigh(M+M.T); w=np.exp(a[0]); av=a[1]; A2=av*np.sqrt(w)@av.T; W=av*w@av.T
    P=np.linalg.qr(z[n*n:n*n+n*r].reshape(n,r))[0]; P=P@P.T; q=z[n*n+n*r:].reshape(n,n); e=np.linalg.eigh(q+q.T); Q=e[1]*(d0/(1+np.exp(np.clip(e[0]*3,-30,30))))@e[1].T
    A=A2@P@A2; Y=A2@Q@A2; t=np.trace; W3=W@W@W; S=A+Y; R=t(W3@P)+3*t(W3@Q)+(d0+cc)*t(W@Y@Y)-t(S@S@S); return R/t(W@Y@Y)
for n,r in ((2,1),(3,1),(3,2),(4,2)):
    for d0 in (.45,1.):
        b=min(minimize(slack,rng.normal(size=2*n*n+n*r),args=(n,r,0.,d0),method='BFGS',options=dict(maxiter=300)).fun for _ in range(12)); print(n,r,d0,'needed c >= %.4f (have %.4f)'%(-b,c),flush=True)
