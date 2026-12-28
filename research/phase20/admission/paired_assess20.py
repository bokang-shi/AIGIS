"""Compact measurement of sealed predictions only, on the approved Original development bank.
Matches bench.metrics, including division by the full positive denominator.
"""
import numpy as np
from scipy.special import stdtrit
from pathlib import Path
import os,csv,io
from types import SimpleNamespace as NS
import admit20 as c
MAIN='836f047c7e3cf0d5dbbe71568733d9bc41b43995e60e1b57c8c04c7ebf92ae3f'
RARE='7d3f6710b996d2749352687ec9bf097e989cac76aceec6bf85ff9e770438dc59'
def bank():
    path=(Path(os.environ['BEN'])/'inputs' if c.REMOTE else c.OLDIN)/'bank_dev.npz'
    x=c.read(c.pin(path,MAIN),'q','groups','pos','neg','fold','family','sparse','ok')
    c.eq(x['q'],np.arange(21856))
    n=np.bincount(x['pos']//c.T,minlength=21856)
    w=np.bincount(x['neg']//c.T,minlength=21856)
    assert len(np.unique(x['groups']))==3679 and (n>0).sum()==18164 and n.sum()==23253
    keys=np.r_[x['pos'],x['neg']]
    assert len(np.unique(keys))==len(keys)
    ix=np.argsort(keys)
    events=np.r_[np.ones(len(x['pos']),'i1'),-np.ones(len(x['neg']),'i1')]
    b=NS(n=n,w=w,key=np.r_[keys[ix],np.iinfo('i8').max],event=np.r_[events[ix],np.int8(0)],
       q=x['q'],fold=x['fold'],ok=x['ok'],sparse=x['sparse'],group=x['groups'],family=x['family'])
    anchors=c.anchor()
    a=values(b,b.q,anchors['registered_dominance'])
    assert abs(a.ap[n>0].mean()-.76920515078)<1e-9
    c.eq([a.pos.sum(),a.neg.sum(),a.first.sum(),a.bad.sum()],[19564,7879,13375,1466])
    return b
def events(b,q,order):
    if order.shape!=(len(q),10)or order.min()<0 or order.max()>=c.T or not b.ok[order].all():
        raise ValueError('Wrong target labels')
    assert (np.diff(np.sort(order,axis=1),axis=1)>0).all()
    keys=q[:,None]*c.T+order
    z=np.searchsorted(b.key,keys)
    return np.where(b.key[z]==keys,b.event[z],0)
def values(b,q,order):
    y=events(b,q,order)
    pos=y>0;neg=y<0;hits=pos.sum(1);weak=neg.sum(1)
    n=b.n[q];nw=b.w[q]
    win=(pos*(nw[:,None]-neg.cumsum(1))).sum(1)
    preference=(win+.5*(n-hits)*(nw-weak))/(n*nw).clip(1)
    return NS(ap=(pos*pos.cumsum(1)/np.arange(1,11)).sum(1)/n.clip(1),pos=pos,neg=neg,order=order,
          active=hits,weak=weak,first=pos[:,0]*1.,bad=neg[:,0]*1.,recall=hits/n.clip(1),
          choice=preference)
def ci(x,g,count=False):
    if len(x)==0:return None,None,None
    _,idx=np.unique(g,return_inverse=True)
    m=float(np.mean(x))
    ratio=len(x)if count else 1.
    u=np.bincount(idx.ravel(),weights=x-m)
    k=len(u)
    if k<2:return m*ratio,None,None
    half=stdtrit(k-1,.975)*np.sqrt((k/(k-1))*np.dot(u,u))/len(x)
    return m*ratio,(m-half)*ratio,(m+half)*ratio
def compare(b,q,a,d,name,reference,scope='block'):
    mask=b.n[q]>0;g=b.group[q];both=mask&(b.w[q]>0)
    change=np.any(a.order!=d.order,axis=1)
    enter=(a.order[:,:,None]!=d.order[:,None,:]).all(2)
    lost=(d.order[:,:,None]!=a.order[:,None,:]).all(2)
    added=enter&a.pos
    data=dict(name=name,reference=reference,scope=scope,queries=len(q),positive=int(mask.sum()),both=int(both.sum()),
           groups=len(np.unique(g)),changed=int(change.sum()),membership=np.sum(enter.any(1)),
           first_changed=np.sum(a.order[:,0]!=d.order[:,0]),
           active_added=added.sum(),active_lost=(lost&d.pos).sum(),
           weak_added=(enter&a.neg).sum(),weak_lost=(lost&d.neg).sum(),
           active1_added=((a.first>d.first)).sum(),active1_lost=(a.first<d.first).sum(),
           weak1_added=(a.bad>d.bad).sum(),weak1_lost=(a.bad<d.bad).sum(),
           new_receptors=len(np.unique(a.order[added])),new_families=len(np.unique(b.family[a.order[added]])),
           benefit_groups=len(np.unique(g[added.any(1)])))
    for field,kind,selection in (('ap',False,mask),('recall',False,mask),('choice',False,both),
          ('active',True,np.ones(len(q),bool)),('weak',True,np.ones(len(q),bool)),
          ('first',True,mask),('bad',True,np.ones(len(q),bool))):
        value=getattr(a,field)[selection];base=getattr(d,field)[selection]
        data[field]=float(value.sum()if kind else value.mean())if len(value) else None
        data['base_'+field]=float(base.sum()if kind else base.mean())if len(base) else None
        data[field+'_delta'],data[field+'_low'],data[field+'_high']=ci(value-base,g[selection],kind)
    delta=a.ap-d.ap
    uniq,inverse=np.unique(g[mask],return_inverse=True)
    w=np.bincount(inverse.ravel(),weights=delta[mask])
    positive=uniq[np.argsort(-w,kind='stable')[w[np.argsort(-w,kind='stable')]>1e-12]]
    data.update(better=int((delta[mask]>1e-12).sum()),worse=int((delta[mask]<-1e-12).sum()),
                winning=int((w>1e-12).sum()),losing=int((w<-1e-12).sum()))
    for tag,omit in [('one',positive[:1]),('three',positive[:3]),('ten',[10])]:
        used=mask&~np.isin(g,omit)
        data['exclude_'+tag]=','.join(map(str,omit))
        data['without_'+tag]=float(delta[used].mean())if used.any() else None
        data['first_without_'+tag]=int((a.first-d.first)[used].sum())
    return data
def table(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    stream=io.StringIO()
    output=csv.DictWriter(stream,fieldnames=fields,delimiter='\t',lineterminator='\n')
    output.writeheader();output.writerows(rows)
    return c.write(p,lambda f:f.write(stream.getvalue().encode()))

