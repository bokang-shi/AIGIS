"""Proper sampled list loss with multiple positives and no positive-positive competition."""
import numpy as np
from scipy.special import expit

class Contest:
    """The diagonal returned to boosting is the exact Hessian diagonal."""
    def __init__(self,q,z,w,cost=1.):
        q,self.group=np.unique(np.asarray(q),return_inverse=True)
        self.group=self.group.reshape(-1)
        self.keep=np.asarray(z)>0
        i=self.group
        assert np.all(w>0) and np.any(self.keep)
        self.m=len(q);self.cost=cost
        n=np.bincount(i,weights=self.keep,minlength=self.m)
        self.row=(self.keep*w/np.maximum(n[i],1.)).astype('d')
        mapping=np.ones(self.m,'d')
        mapping[i[z!=0]]=w[z!=0]
        assert np.allclose(mapping[i[z!=0]],w[z!=0])
        self.negative=np.where(self.keep,0.,w.astype('d')/mapping[i]*np.where(z<0,cost,1.))
        sizes=np.bincount(i,weights=self.negative,minlength=self.m)
        assert (sizes[n>0]>0).all()
        self.offset=np.log(w[self.keep].sum(dtype='d')/w[~self.keep].sum(dtype='d'))
        self.bin=.25*w.astype('d')

    def value(self,x):
        t=np.exp(x)*self.negative
        total=np.bincount(self.group,weights=t,minlength=self.m)[self.group]
        d=x+self.offset
        return (self.row*np.log1p(total*np.exp(-x))).sum()+(self.bin*np.logaddexp(0.,np.where(self.keep,-d,d))).sum()

    def __call__(self,x,data=None):
        i=self.group
        e=np.exp(x)
        t=e*self.negative
        total=np.bincount(i,weights=t,minlength=self.m)[i]
        den=1./(e+total)
        s=np.bincount(i,weights=self.row*den,minlength=self.m)[i]
        s2=np.bincount(i,weights=self.row*(den**2),minlength=self.m)[i]
        b=expit(x+self.offset)
        g=self.bin*(b-self.keep)+t*s-self.row*total*den
        h=self.bin*b*(1.-b)+t*s-(t**2)*s2+self.row*total*e*den**2
        return g,np.maximum(1.e-12,h)

def check():
    z=np.array([-1,-1,0,1,0,0,1,1,-1,0,1,0,0])
    q=np.array([0,0,1,1,2,2,1,1,1,4,4,4,4])
    w=np.where(z!=0,1.,np.array([1.,1.,6.,1.,6.,4.,1.,1.,1.,9.,1.,6.,2.]))
    x=np.random.default_rng(4051).normal(0,4.,len(q))
    for c in (1.,8.):
        f=Contest(q,z,w,c)
        g,h=f(x)
        step=1.e-5
        for j,dx in enumerate(step*np.eye(len(q))):
            np.testing.assert_allclose((f.value(x+dx)-f.value(x-dx))/(2*step),g[j],rtol=1.e-6,atol=1.e-8)
            np.testing.assert_allclose((f(x+dx)[0][j]-f(x-dx)[0][j])/(2*step),h[j],rtol=1.e-6,atol=1.e-8)
    return True
if __name__=='__main__':
    print('DIFFERENCE CHECK',check())
