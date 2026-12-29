"""Independent, target-pair historical training panels for selectivity experts.

A pair qualifies solely through dated C/P responses under full identity
closure. Requested scores are a lazy evaluation cache. Every query-local
call would receive the identical pair fit when issued separately.
"""
from extended_pairs22 import *
from extended_offer22 import packets
from identify22 import W as HISTORICAL
from scipy.sparse import csr_matrix
import psutil
from collections import defaultdict
LOCATION=OUT/'retrospective/epitopes'
LOWER=10;MINORITY=2
def memory(group='rss',limit=686):
    p=psutil.Process().memory_info()
    rss=max(p.rss,getattr(p,'peak_wset',0),getattr(p,'private',0))//2**20
    log(group,rss,psutil.virtual_memory().available//2**20)
    if rss>limit:raise MemoryError((group,rss))
    return rss
def corpus():
    z=read(check(EARLY/'completion/episodes.npz',EPISODES),'i','t','y','scaffold','representative','eligible')
    m=episodes()
    external=np.flatnonzero(~m['disjoint'])
    assert len(external)==CP
    ring,rows=collapse()
    retained=rows[rows<CP];index=external[retained]
    guard=OUT/'retrospective/inspection/expanded_audit.json'
    token=file(guard)
    assert token['cohorts']['all_sources']['any']==0 and token['conflicting_queries']==0
    assert len(index)==440759 and sig(index)=='6922a805db689e50d96a2ce314fce89640c29cfae3698f177005fa6a67ab3c95'
    flag=np.zeros(len(m['disjoint']),bool);flag[index]=True
    valid=flag[z['i']]
    person=np.searchsorted(index,z['i'][valid]);targets=z['eligible'][z['t'][valid]]
    y=z['y'][valid]
    assert len(person)==690642 and np.all(np.diff(person*P+targets)>0)
    assert (np.abs(y)==1).all()
    eq(roster()['eligible'],z['eligible'])
    order=np.lexsort((person,targets))
    ptr=np.r_[0,np.cumsum(np.bincount(targets,minlength=P))]
    return NS(ptr=ptr,ligand=person[order],y=y[order],molecule=z['representative'][index],
           scaffold=z['scaffold'][index],strict=~ring.strict[retained],axis=z['eligible'],
           receipt=dict(index=sig(index),guard=ring.receipt,cut=sha(guard),previous=EPISODES,
              membership=sha(OUT/'identity/eligibility.npz'),events=sig(np.flatnonzero(valid))))
def areas(key):
    return np.minimum(key[0],key[1]).astype('i8')*P+np.maximum(key[0],key[1])
def inventory(d):
    q=np.flatnonzero(roster()['safe'])
    initial=packets(q)
    codes=[]
    for label,a in initial.items():
        checkorder(a,d.axis)
        x=a[q].astype('i4')
        for j in range(3):
            hi=K if j==0 else 7
            pair=areas((x[:,j:j+1],x[:,j+1:hi]))
            codes.append((pair*N+q[:,None]).ravel())
    union=np.unique(np.concatenate(codes));pair=np.unique(union//N)
    p=ledger();t,j=np.divmod(pair,P)
    hist=cell(p.cp,t,j)
    both,one,two,neither=hist
    use=((one+two)>=LOWER)&(np.minimum(one,two)>=MINORITY)
    selected=pair[use]
    calls=union[np.isin(union//N,selected)]
    req,chosen,count=np.unique(calls//N,return_index=True,return_counts=True)
    eq(req,selected)
    return NS(pair=req,ptr=np.r_[chosen,len(calls)],q=(calls%N).astype('i4'),
           hist=hist[:,use].T.astype('i4'),
           receipt=dict(requests=sig(calls),leaders={k:sig(a)for k,a in initial.items()},
                    screen=p.digest,minimum=LOWER,direction=MINORITY))
def panel(d,x):
    fields=defaultdict(list);sizes=[]
    for j,code in enumerate(x.pair):
        left,right=divmod(int(code),P)
        def on(t):return slice(d.ptr[t],d.ptr[t+1])
        first=on(left);second=on(right)
        i,k,l=np.intersect1d(d.ligand[first],d.ligand[second],assume_unique=True,return_indices=True)
        a=d.y[first][k];b=d.y[second][l]
        totals=[((a==m)&(b==n)).sum()for m,n in ((1,1),(1,-1),(-1,1),(-1,-1))]
        assert np.array_equal(totals,x.hist[j])
        retain=a!=b;who=i[retain]
        fields['polarity'].append(a[retain].astype('i1'))
        fields['molecule'].append(d.molecule[who])
        fields['strict'].append(d.strict[who])
        fields['scaffold'].append(d.scaffold[who])
        sizes.append(len(who))
    y={k:np.concatenate(v)for k,v in fields.items()}
    y['ptr']=np.cumsum(np.r_[0,sizes])
    inputaxis=np.unique(np.r_[y['molecule'],HISTORICAL+x.q])
    y['training']=np.searchsorted(inputaxis,y['molecule']).astype('i4')
    y['probe']=np.searchsorted(inputaxis,HISTORICAL+x.q).astype('i4')
    y['address']=inputaxis.astype('i4')
    assert not np.intersect1d(y['training'],y['probe']).size
    y.update(pair=x.pair,query=x.q,requests=x.ptr,stats=x.hist)
    return y
def main():
    d=corpus();memory('historical')
    x=inventory(d);memory('inventory')
    data=panel(d,x);memory('panels')
    out=LOCATION/'panel.npz'
    npz(out,**data)
    report(out.with_suffix('.json'),dict(issuer=sha(Path(__file__)),archive=d.receipt,request=x.receipt,
        size={k:len(v)for k,v in data.items()},slots=sha(out),data={k:sig(v)for k,v in data.items()},
        historic=HISTORICAL,entry=sha(HERE/'extended_offer22.py'),ledger=sha(HERE/'extended_pairs22.py')))
    log('panels',len(x.pair),'scores',len(x.q),'unique',len(data['address']),'historical',int((data['address']<HISTORICAL).sum()))
if __name__=='__main__':
    main()
