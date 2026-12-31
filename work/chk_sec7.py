# numerical checks of the formulas used in section 7
import numpy as np; from math import *; from scipy import integrate, special
Lc=lambda g,d: gamma(g+1)/((4*pi)**(d/2)*gamma(g+d/2+1)); Kc=lambda d: d/(d+2)*4*pi*gamma(1+d/2)**(2/d)
for d in (3,4,7):
    La=2/3*Lc(1.5,d); Cc=(d+1)/(d+3)*(2/((d+3)*La))**(2/(d+1)); q=d/(3*Kc(d))*(3*Cc/(d+1))**((d+1)/d); print('q0',d,q**(-d/2), sqrt(pi)/2/sqrt(3)*(d+3)**((d+3)/2)/(d+2)**((d+2)/2)*gamma((d+4)/2)/gamma((d+5)/2))
    # optimisation of (1+B)a^1.5 V - La a^(3(d-1)/4)V^((d+3)/2) - M/3 a^6
    from scipy.optimize import minimize
    B,M=.05,1.2; r=minimize(lambda z:-((1+B)*exp(1.5*z[0]+z[1])-La*exp(.75*(d-1)*z[0]+(d+3)/2*z[1])-M/3*exp(6*z[0])),[.3,.5],method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-12)); print('  Y K',-r.fun, q*(1+B)**((d+3)/d)*M**(-1/d)*Kc(d))
# log-normal two-state cost
rng=np.random.default_rng(0); d,v=3,.11; X,Y=rng.normal(size=(2,4000000))*sqrt(v); a=exp(d*v/3); print('theta', np.mean(np.exp(d*np.minimum(X,Y))*.5*(a*np.exp(-(X+Y)/3)+np.exp((X+Y)/3)/a))/exp(d*d*v/2), exp(v/9)*erfc(d*sqrt(v)/2))
# lift inequality with an operator weight, and one-dimensional weighted inequality: random smooth families on a grid
n=800; x=np.linspace(-8,8,n); h=x[1]-x[0]; worst=[9,9]
kN=674567/200000
for tr in range(300):
    N=rng.integers(1,4); m=rng.integers(1,4); U=sum(rng.normal(size=(N,m,1))*np.exp(-(x-rng.normal()*2)**2/rng.uniform(.3,3)) for _ in range(3)); c=rng.normal(size=(m,m)); w0=np.exp(np.sin(x*rng.uniform(.2,1)+rng.normal())[:,None]*rng.normal(size=m)*.7); Q=np.linalg.qr(c)[0]
    A=np.einsum('ij,xj,kj->xik',Q,w0,Q); Ai=np.einsum('ij,xj,kj->xik',Q,1/w0,Q); Ux=np.moveaxis(U,2,0); dU=np.gradient(Ux,h,axis=0,edge_order=2)
    D=np.einsum('xia,xab,xjb->ij',Ux,A,Ux)*h; R=np.einsum('xia,xib->xab',Ux,Ux); l=np.einsum('xia,xab,xib->',dU,Ai,dU)*h+np.trace(D@D@D)/3; rr=2*np.einsum('xab,xbc,xca->',A,R,R)*h; worst[0]=min(worst[0],(l-rr)/l)
    vv=Ux[:,:,0]; r=(vv**2).sum(1); G=(vv.T@vv)*h; b=exp(rng.normal()); dv=np.gradient(vv,h,axis=0,edge_order=2); ds=np.gradient(np.sqrt(r+1e-14),h); L=(dv**2).sum()*h+b/2*np.trace(G@G); RR=kN*b**(2/3)/2*(r**(5/3)).sum()*h+(ds**2).sum()*h/9; worst[1]=min(worst[1],(L-RR)/L)
print('smallest relative slack: lift %.3e, one-dimensional %.3e'%tuple(worst))
