"""Matched protocol controls for the historical polar-environment contrast.

Sensitivity arms refit both orientation eligibility and the local molecular
model on the restricted signed donor set. No previous direction is retained.
The caller supplies two nominees without a query group, endpoint or date.
"""
from site_history22 import trusted,VOLUME,inputs
from site_prob22 import inventory,matrix,estimates,LOCATION,INVENTORY,ORIGIN
from site_operator22 import initial,BAL,FRONT
from vault import *
from types import SimpleNamespace as NS
from scipy.sparse import csr_matrix
import argparse
PATH=VOLUME/'arms'
def framework(d):
    p=LOCATION/'families/index.json';m=file(p)
    check(HERE/'site_family22.py',m['source'])
    assert m['archive']==ORIGIN
    v=read(check(p.with_suffix('.npz'),m['output']))
    idx=np.searchsorted(v['address'],d.molecule)
    eq(v['address'][idx],d.molecule)
    allow=v['valid'][idx]
    cut=v['excluded'][idx]
    assert not np.any(d.strict&cut[:,0])
    return NS(allow=allow,excluded=cut,framework=v['scaffold'][idx],digest=sha(p))
def masks(d,f,h):
    valid=d.strict
    out=dict(original=np.ones(len(valid),bool),strict=valid,
         framework=valid&f.allow&~f.excluded[:,1],
         skeleton=valid&f.allow&~f.excluded.any(1),
         paired=valid&h.direct,matched=valid&h.complete,
         represented=valid&h.complete&h.representative,
         assigned=valid&h.complete&(h.year[:,0]==h.year[:,1]))
    out['framework_matched']=out['framework']&h.complete
    out['skeleton_matched']=out['skeleton']&h.complete
    for year in (2019,2020,2021,2022):
        out['through%d'%year]=valid&(h.day<=year)
    for code in (0,1):
        out['endpoint%d'%code]=valid&h.complete&(h.e[:,0]==code)
    x=valid&h.complete
    for label in ('paper','scaffold','year','family'):
        result=x.copy()
        for j in np.flatnonzero(np.diff(d.ptr)>=45):
            sl=slice(*d.ptr[j:j+2]);accept=x[sl];y=d.polarity[sl]
            key=dict(paper=h.doc[sl,0],scaffold=d.scaffold[sl],year=h.day[sl],family=f.framework[sl,1])[label]
            if not np.any(accept):continue
            for sign in (-1,1):
                who=(y==sign)&accept
                if not who.any():continue
                value,n=np.unique(key[who],return_counts=True)
                t=np.argmax(n)
                result[sl]&=key!=value[t]
        out['omit_dominant_'+label]=result
    return out
def projected(kind,n):
    folder=LOCATION.parent/'fingerprints'
    p=folder/'complete.json';src=file(p)
    assert src['config']['addresses']==ORIGIN
    check(HERE/'isomer_vocabulary22.py',src['config']['code'])
    sizes=[];items=[];weights=[]
    for k,h in sorted(src['files'].items()):
        rec=folder/k
        m=file(check(rec,h))
        q=check(rec.with_suffix('.npz'),m['arrays'])
        a,b,c=read(q,kind+'_size',kind+'_index',kind+'_count').values()
        sizes.append(a);items.append(b);weights.append(c)
    count=np.concatenate(sizes)
    key=np.concatenate(items);value=np.concatenate(weights)
    del items,weights
    axis=np.unique(key)
    c=np.empty(len(key),'i4')
    for i in range(0,len(key),131072):c[i:i+131072]=np.searchsorted(axis,key[i:i+131072])
    ptr=np.r_[0,count.cumsum()].astype('i4')
    assert len(count)==n and len(c)==ptr[-1]
    return csr_matrix((value,c,ptr),shape=(n,len(axis))),sha(p)
def nominations(d):
    source,q=initial()
    common=np.repeat(d.pair,np.diff(d.requests))*N+d.query
    requested={}
    for name,arr in source.items():
        a=arr[:,1];b=arr[:,0]
        key=(np.minimum(a,b).astype('i8')*P+np.maximum(a,b))*N+q
        ix=np.searchsorted(common,key).clip(max=len(common)-1)
        part=common[ix]==key
        requested[name]=dict(index=ix,present=part,orientation=np.where(a<b,1,-1).astype('i1'),base=arr)
    touched=np.unique(np.concatenate([r['index'][r['present']]for r in requested.values()]))
    return requested,q,touched
def register():
    d,h=inputs();assert h==ORIGIN
    x,t=trusted();f=framework(d)
    scenarios=masks(d,f,x)
    plans,q,indices=nominations(d)
    pairid=np.repeat(np.arange(len(d.pair)),np.diff(d.requests))[indices]
    y=d.polarity
    sizes=[];contrasts=[];counts=[]
    for key,m in scenarios.items():
        n=np.add.reduceat(m.astype('i4'),d.ptr[:-1])
        p=np.add.reduceat(((y>0)&m).astype('i4'),d.ptr[:-1])
        sizes.append(n);contrasts.append(np.minimum(p,n-p));counts.append(p)
    fields=dict(size=np.stack(sizes),minority=np.stack(contrasts),positive=np.stack(counts))
    prior=(2.*fields['positive']-fields['size'])/(fields['size']+2.)
    active=(fields['size']>=45)&(fields['minority']>=10)&(np.abs(prior)>.05)&(np.abs(prior)<.86)
    return NS(d=d,selected=scenarios,q=q,plans=plans,requests=indices,pairid=pairid,prior=prior,
         active=active,fields=fields,
         source=dict(dates=t,scaffold=f.digest,inventory=INVENTORY,panel=h,balanced=BAL,frontier=FRONT,
           tags=list(scenarios),masks={k:sig(a)for k,a in scenarios.items()},issuer=sha(Path(__file__))))
def compute(r,channel):
    path=PATH/(channel+'.npz')
    spec=path.with_suffix('.json')
    if spec.is_file():
        doc=file(spec);assert doc['test']==r.source
        check(path,doc['packet']);return sha(spec)
    d=r.d
    if channel in ('family','stereo','paths','torsions'):
        M,ctrl=projected(channel,len(d.address))
    else:M=matrix(inventory(),channel,len(d.address));ctrl=INVENTORY
    shape=(len(r.selected),len(r.requests))
    scores=np.zeros(shape,'f');near=np.zeros_like(scores);plain=np.zeros_like(scores);knn=np.zeros_like(scores)
    variants=list(r.selected)
    nfit=0;start=time.time()
    for j in np.unique(r.pairid):
        if not r.active[:,j].any():continue
        sl=slice(*d.ptr[j:j+2]);trials=np.flatnonzero(r.pairid==j)
        probe=r.requests[trials]
        M0=M[np.r_[d.training[sl],d.probe[probe]]]
        cache={}
        for i in np.flatnonzero(r.active[:,j]):
            mask=r.selected[variants[i]][sl]
            token=np.packbits(mask).tobytes()
            if token not in cache:
                y=d.polarity[sl].astype('f')
                cache[token]=estimates(M0,y,d.scaffold[sl],mask)
                nfit+=1
            out=cache[token]
            scores[i,trials]=out['weighted_centroid'];near[i,trials]=out['similarity']
            plain[i,trials]=out['centroid'];knn[i,trials]=out['knn']
    npz(path,centred=scores,near=near,plain=plain,knn=knn)
    report(spec,dict(test=r.source,packet=sha(path),vocabulary=ctrl,requests=sig(r.requests),fits=nfit,channel=channel))
    log('control',channel,M.shape,nfit,round(time.time()-start,2))
    return sha(spec)
def run(channels):
    r=register()
    body=dict(q=r.q,call=r.requests,pairid=r.pairid,prior=r.prior,eligibility=r.active,**r.fields)
    p=PATH/'manifest.npz'
    if not p.exists():npz(p,**body)
    else:
        for k,v in read(p).items():eq(body[k],v)
    m=dict(test=r.source,assets=sha(p),codes=sig(r.d.pair))
    if not p.with_suffix('.json').exists():report(p.with_suffix('.json'),m)
    else:assert m==file(p.with_suffix('.json'))
    for name in channels:
        compute(r,name);gc.collect()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('channels',nargs='+')
    run(a.parse_args().channels)
