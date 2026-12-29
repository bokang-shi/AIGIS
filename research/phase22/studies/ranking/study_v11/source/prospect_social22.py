"""Verified library packets, with calendar splits and peer controls."""
from prospect_network22 import *
def readout(source,d):
    root,work=folder(source)
    p=root/'complete.json'
    doc=json.loads(p.read_bytes());assert doc['engine']==implementation()and doc['control']==d.pin
    assert sorted(int(z)for z in doc['cards'])==list(range(START,FUTURE+1))
    return NS(root=root,temp=work,proof=doc['cards'],release=doc['release'],job=doc['job'],digest=sha(p))
def unpack_annual(yr,m,d):
    card=m.root/f'{yr}.json'
    assert sha(card)==m.proof[str(yr)]
    x=json.loads(card.read_bytes());assert x['engine']==implementation()
    f=frame(d,yr);assert f.control==x['source']['selection']and d.pin==x['source']['inputs']
    path=m.temp/f'{yr}.npz'
    a=data(path,x['archive'],x['fields'])
    for k,h in x['fields'].items():assert digest(a[k])==h
    n=len(f.index);eq=np.testing.assert_array_equal
    eq(f.index,a['q'])
    ids=a['ids'];own=a['owner'];who=a['links'];group=a['library']
    assert ids.shape==(n,80)and ids.min()>=-1 and ids.max()<S and (ids[:,0]>=0).all()
    assert a['context'].shape==(S,34)and a['features'].shape==(n,64,64)
    assert a['peers'].shape==(n,80,48)
    eq(own[own],own);eq(own[who],who)
    assert (group[who]==group[:,None]).all()and (own[:,None]!=who).all()
    assert len(np.unique(own))==sum(k['owners']for k in x['libraries'])
    assert np.isfinite(a['features']).all()and np.isfinite(a['peers']).all()
    if yr<FUTURE:assert (own==np.arange(n)).all()
    return NS(**a,info=f,columns=x['columns'],calendar=x['calendar'],date=yr)
def batch(source,d,dev):
    p=readout(source,d)
    blocks={};information={};columns=None
    for year in range(START,FUTURE+1):
        b=unpack_annual(year,p,d)
        f=b.info
        if columns is None:columns=b.columns
        assert columns==b.columns and len(columns)==64
        put=lambda x,dtype:torch.as_tensor(x,dtype=dtype,device=dev)
        n=len(b.q)
        features=torch.zeros((n,80,112),device=dev,dtype=torch.float16)
        features[:,:64,:64]=put(b.features,torch.float16)
        features[:,:,64:]=put(b.peers,torch.float16)
        z=NS(n=n,position=b.q,fingerprints=put(d.fp[b.q],torch.uint8),
              local=put(b.ids,torch.long),features=features,annual=put(b.context,torch.float32))
        if year<FUTURE:
            chosen=f.observed;row=np.searchsorted(f.index,d.i[chosen])
            np.testing.assert_array_equal(d.i[chosen],f.index[row])
            assert np.all(np.diff(row)>=0)
            count=np.bincount(row,minlength=n);assert count.min()>=1
            z.count=count;z.indptr=put(count.cumsum()-count,torch.long);z.degree=put(count,torch.long)
            z.t=put(d.t[chosen],torch.long);z.y=put(d.y[chosen]>0,torch.float32)
            z.px=put(d.px[chosen],torch.float32);z.test=put(d.observed[chosen],torch.float32)
        else:assert not len(f.observed)
        blocks[year]=z
        information[str(year)]=dict(inputs=p.proof[str(year)],control=f.control,report=digest(b.context))
        log('cohort',year,n,len(f.observed),len(np.unique(b.library)))
    return NS(groups=blocks,protocol=dict(evidence=p.digest,control=d.pin,cohorts=information,source=source,columns=columns),
           receptors=d.protein,q=d.q,axis=d.axis)
