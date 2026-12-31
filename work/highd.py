import numpy as np, sys
from math import lgamma,exp,log,pi,sqrt,erfc
from scipy.optimize import minimize,brentq
CN={.4:3.4005,.5:3.5005,.6:3.6005,.75:3.7505,.9:3.9005,1.:4.0005}
rN=1.00001086
def q0(d): return exp(-2/d*(log(rN*sqrt(pi)/2/sqrt(3))+(d+3)/2*log(d+3)-(d+2)/2*log(d+2)+lgamma((d+4)/2)-lgamma((d+5)/2)))
def branch(d,d0,B,v):
    c2=CN[d0]; D0=d0*exp((d+2)*v)*(B/d0)**((d+2)/d); J0=1+1/(d*d*v); th=exp(v/9)*erfc(d*sqrt(v)/2); M=1+3*B+c2*th*d0*B; Y=q0(d)*(1+B)**((d+3)/d)*M**(-1/d); K=Y-D0
    xi=.75**np.arange(d); base=(1+xi/3/d)**2-1; base[-1]=8/9*(1+xi[-1]/3/d)**2-1; C=base*(1+B)+J0*B
    return (lambda u: np.sqrt(np.prod(1+C*u))/K**(d/2)) if K>0 else (lambda u:9.)
def best(d,RX):
    R1=lambda u: rN*RX*(1-u/(9*(d-2)))**((d-2)/2); o=(9,)
    for d0 in CN:
        def f(p):
            B,v=np.exp(p); R2=branch(d,d0,B,v); g=lambda u:R1(u)-R2(u)
            if g(0)<0: return 5+R2(0)
            if g(1)>0: return R1(1)
            return R1(brentq(g,0,1))
        r=minimize(f,[log(.035),log(1.45/d/d)],method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-10,maxiter=2000))
        if r.fun<o[0]:
            B,v=np.exp(r.x); R2=branch(d,d0,B,v); o=(r.fun,d0,B,v*d*d,brentq(lambda u:R1(u)-R2(u),0,1) if R1(0)>R2(0) else None,R2(0))
    return o
if __name__=='__main__':
    for RX in map(float,sys.argv[1:]):
        for d in list(range(3,21))+[30,60,200]: print(RX,d,best(d,RX))
