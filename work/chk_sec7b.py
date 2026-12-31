# pointwise check of the gradient and momentum terms of the population (section 7.5): one direction, rho, rho' random
import numpy as np; from math import *
rng=np.random.default_rng(1); worst=0
for _ in range(20):
    d=int(rng.integers(3,8)); v=rng.uniform(.03,.3); d0=rng.uniform(.3,.9); B=rng.uniform(.01,.1); dl=rng.uniform(.01,2); r=rng.uniform(.05,2); rp=rng.normal()
    om=(4*pi)**(-d/2)/gamma(1+d/2); t0=(B/d0*exp(-d*d*v/2))**(1/d); eta=.75**rng.integers(0,d)/(3*d)
    def f(rho,t): rd=rho+dl; s=t0*(rd/om)**(1/d); return np.sqrt(d0*rho/rd*np.exp(-np.log(t/s)**2/(2*v))/sqrt(2*pi*v))
    s=t0*((r+dl)/om)**(1/d); y=np.linspace(-14*sqrt(v),14*sqrt(v)+(d+2)*v,20001); t=s*np.exp(y); h0=y[1]-y[0]; e=1e-5
    F=f(r,t); dF=(f(r+e*rp,t)-f(r-e*rp,t))/(2*e); g=eta/2*rp/(r+dl); h=r/(r+dl); W=rp**2/(4*r)
    grad=(om*t**d*(dF+g*F)**2).sum()*h0; form=B*W*((1+eta*h)**2-1+1+h*h/(d*d*v)); dens=(om*t**d*F**2).sum()*h0
    mom=(d/(d+2)*om*t**(d+2)*F**2).sum()*h0; K=4*pi*d/(d+2)*gamma(1+d/2)**(2/d); D0=d0*exp((d+2)*v)*(B/d0)**((d+2)/d)
    worst=max(worst,abs(grad/form-1),abs(dens/(B*r)-1),abs(mom/(K*D0*r*(r+dl)**(2/d))-1))
print('largest relative deviation of density, momentum and gradient terms: %.1e'%worst)
