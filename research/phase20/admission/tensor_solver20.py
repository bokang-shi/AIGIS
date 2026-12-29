"""Matrix-free observed-cell normal equations with explicit block preconditioning."""
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor
import os,sys,time
import numpy as np
from scipy.linalg import cholesky,eigh
from scipy.linalg.lapack import dtrtri
import tensor_source20 as source
from tensor_source20 import c
FILES=source.FILES+('tensor_solver20.py',)
LS=3.
LR=16.
L0=8.
TOL=1.e-7
MAX=168
def norm(z):return np.sqrt(np.sum(z*z,dtype='d'))
def condition(b,x,threads):
    n=len(b.donors);d=x.shape[1]
    counts=np.bincount(b.t,weights=b.w[b.q],minlength=n)
    pos=np.bincount(b.t,weights=b.w[b.q]*b.active,minlength=n)
    assert counts.min()>0 and x.shape==(len(b.w),d)
    first=pos.sum()/counts.sum()
    prior=(pos+L0*first)/(counts+L0)
    order=np.argsort(b.t,kind='stable')
    ptr=np.r_[0,np.bincount(b.t,minlength=n).cumsum()]
    eye=np.eye(d)
    inv=np.empty((n,d,d),'d')
    rhs=np.empty((n,d),'d')
    exposure=np.empty((n,d),'d')
    def fit(j):
        obs=order[ptr[j]:ptr[j+1]]
        ids=b.q[obs]
        v=x[ids]
        w=b.w[ids]
        weighted=v.T*w
        C=weighted@v+LS*eye
        L=cholesky(C,lower=True,check_finite=False)
        mat,flag=dtrtri(L,lower=1,overwrite_c=1)
        if flag:raise ArithmeticError('inverse error')
        inv[j]=mat
        exposure[j]=v.T@w
        rhs[j]=weighted@(b.active[obs].astype('d')-prior[j])
    with c.threadpool_limits(1,user_api='blas'):
        with ThreadPoolExecutor(max_workers=threads)as pool:
            for _ in pool.map(fit,range(n)):pass
    g=x.T@(b.w[:,None]*x)
    # Account for tiny nonzero numerical means in the absent-report grid.
    means=counts/b.w.sum()
    exposure-=means[:,None]*(b.w@x)
    eigen,U=eigh(g,check_finite=False)
    return NS(count=counts,positive=pos,bias=first,mean=prior,X=x,J=inv,
           response=rhs,report=exposure,G=g,e=eigen,U=U,panel=b)
def coupling(s,graph):
    donors=s.panel.donors
    if graph is None:
        return NS(H=None,r=None,u=None,Kinv=np.eye(len(donors)))
    K=graph[np.ix_(donors,donors)].astype('d')
    K=(K+K.T)*.5
    r,u=eigh(K,check_finite=False)
    if not (r.min()>-1.e-4 and np.isfinite(r).all()):raise ArithmeticError(('not PSD',r.min(),r.max()))
    H=np.ascontiguousarray((u*(r/(1.+r)))@u.T)
    return NS(H=H,r=1.+r,u=u,Kinv=np.eye(len(donors))-H)
def apply_gram(s,estimate):
    b=s.panel
    value=np.empty_like(estimate)
    order=np.argsort(b.t,kind='stable')
    p=np.r_[0,np.bincount(b.t,minlength=len(b.donors)).cumsum()]
    with c.threadpool_limits(1,user_api='blas'):
        for j in range(len(value)):
            at=b.q[order[p[j]:p[j+1]]]
            z=s.X[at]
            value[j]=z.T@(b.w[at]*(z@estimate[j]))
    return value
def sign(e,s,k):
    def direct(x):return e.multiply(s.J,x)
    def back(x):return e.multiply(s.J,x,True)
    def operator(z):
        if k.H is None:return z
        return z-LS*direct(k.H@back(z))
    # Solve the Cholesky-scaled systems; verify against the unscaled equations.
    b=direct(s.response)
    r=b.copy();p=r.copy();z=np.zeros_like(r)
    rr=float(np.sum(r*r));scale=max(1.e-12,rr)
    for step in range(MAX):
        if rr<=TOL*TOL*scale:break
        Ap=operator(p)
        amount=float(np.sum(p*Ap))
        if amount<=0:raise ArithmeticError('non-positive direction')
        alpha=rr/amount
        z+=alpha*p;r-=alpha*Ap
        next_rr=float(np.sum(r*r))
        p=r+(next_rr/rr)*p
        rr=next_rr
    est=back(z)
    scaled=norm(b-operator(z))/max(1.e-12,norm(b))
    full=norm(apply_gram(s,est)+LS*(k.Kinv@est)-s.response)/max(1.e-12,norm(s.response))
    if not (scaled<1.1*TOL and full<5.e-6):raise ArithmeticError(('incomplete sign solve',step,scaled,full))
    return est,dict(steps=step,scaled=scaled,relative=full)
def report(s,k):
    if k.H is None:
        y=(s.report@s.U)/(s.e+LR)
        est=y@s.U.T
    else:
        y=(k.u.T@s.report@s.U)/(s.e[None,:]+LR/k.r[:,None])
        est=k.u@y@s.U.T
    residual=norm(est@s.G+LR*k.Kinv@est-s.report)/max(1.e-12,norm(s.report))
    if not residual<1.e-8:raise ArithmeticError(('incomplete report solve',residual))
    return est,residual
def explicit(e):
    rng=np.random.default_rng(69951)
    n=49;t=12;d=8
    mask=rng.uniform(size=(n,t))<.25
    mask[0]=True
    q,p=np.nonzero(mask)
    w=rng.uniform(.4,1.,n)
    z=rng.normal(size=(n,d));z-=w@z/w.sum()
    y=rng.random(len(q))>.55
    b=NS(donors=np.arange(t),q=q,t=p,w=w,active=y)
    g=rng.normal(size=(t,t));g=g@g.T/t
    s=condition(b,z,1)
    k=coupling(s,g)
    left=s.J@np.ones((t,d,1))
    right=e.multiply(s.J,np.ones((t,d)))
    np.testing.assert_allclose(left[:,:,0],right,atol=1.e-12)
    a,test=sign(e,s,k)
    u,worst=report(s,k)
    T=np.zeros((len(q),t,d))
    T[np.arange(len(q)),p]=z[q]
    T=T.reshape(len(q),t*d)
    actual=np.linalg.solve(T.T@(w[q,None]*T)+LS*np.kron(k.Kinv,np.eye(d)),s.response.ravel())
    truth=np.linalg.solve(np.kron(np.eye(t),s.G)+LR*np.kron(k.Kinv,np.eye(d)),s.report.ravel())
    np.testing.assert_allclose(actual,a.ravel(),rtol=2.e-6,atol=1.e-7)
    np.testing.assert_allclose(truth,u.ravel(),rtol=1.e-9,atol=1.e-10)
    return dict(signed=float(np.max(abs(actual-a.ravel()))),exposure=float(np.max(abs(truth-u.ravel()))),
                iteration=test,relative=worst)
def graph(a,name):
    x=a.images['matrix'][a.names.index(name)].astype('d')
    x=(x+x.T)*.5
    return x
def pilot():
    e=source.Engine(c.THREADS)
    toy=explicit(e);c.log('TENSOR EXPLICIT',toy)
    a=source.setup()
    b=source.select(a,'family1')
    names=source.REGIMES
    audit={b.tag:b.report}
    for tag in names:
        if tag!=b.tag:audit[tag]=source.select(a,tag).report
    inputs=source.molecules(a)
    x=source.kernel(e,a,b,inputs)
    c.log('TENSOR LIGANDS',b.tag,len(x.x),x.scale)
    s=condition(b,x.x,c.THREADS)
    c.log('TENSOR FACTORS',b.tag,s.J.shape,s.bias)
    K=graph(a,'biological')
    k=coupling(s,K)
    coefficient,check=sign(e,s,k)
    report0,verified=report(s,k)
    c.log('TENSOR VALID',b.tag,check,verified)
    digest=c.save(source.HOME/'trial.json',dict(protocol=c.code(FILES),test=toy,roles=audit,
        landmark=x.protocol,sign=check,report=verified,assessment=False))
    c.log('TENSOR TRIAL',digest)
if __name__=='__main__':
    with c.threadpool_limits(c.THREADS,user_api='blas'):pilot()
