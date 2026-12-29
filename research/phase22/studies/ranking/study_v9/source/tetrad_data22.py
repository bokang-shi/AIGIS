"""Matched double differences over historical reversible receptor pairs.

Receiver identities never enter the assay terms. Both directions of every
historical reversal are explicitly observed, and only one representative
of each transitive chemical component can contribute training labels.
"""
from themes22 import *
from condense22 import ORD
from thematic22 import atomic,record
OMIT=(9021,167551,179528,183164,184290,189179,192102,192145,194678,206667,212694,217526,218771)
SECOND=(4522,4524,16566,79585,79586,189686,195906,232281,266087,266088,373788)
VERIFY=dict(rows='6922a805db689e50d96a2ce314fce89640c29cfae3698f177005fa6a67ab3c95',
    address='e16bb74db7cd890e6a6189c660ea47964658216d9daea18cfa9d05f1fb3f44ef',
    receptor='6249d72386aa314e993bcbe25bdf8c685c02e0cb6c8b0916642d9869fdc108b8',
    sign='1e9ec2a38155f87b56dd325402d86b49b670aff33b4e2d73e458bd9f95b91aae',
    paired='1cff8fde32848b37d3277f3e53ae096fdd6da44926dbb7836e495d8a4640bd61')
CUSTODY='682b26fcf01b1187afea0ade5b05516b8a7e8ce348afae4a406e98e0e0569b28'
SUBSET='a3b2ca1918dd82ed2d20dee5ce1248448aece6c31c6f4a59f21e606e97889e8a'
def roles(root,archive):
    d=history(root/'direction18.npz',root/'series_wide.npz')
    rows=np.delete(np.arange(d.n,dtype='i8'),np.union1d(OMIT,SECOND))
    assert len(rows)==440759 and digest(rows)==VERIFY['rows']
    allow=np.zeros(d.n,bool);allow[rows]=True
    selected=allow[d.i]
    i=np.searchsorted(rows,d.i[selected])
    t=d.t[selected].astype('i8')
    y=(2*d.y[selected].astype('i1')-1).astype('i1')
    assert digest(i.astype('i4'))==VERIFY['address']and digest(t.astype('i2'))==VERIFY['receptor']
    assert digest(y)==VERIFY['sign']and np.all(np.diff(i*S+t)>0)
    strength=d.px[selected]
    observed=np.isfinite(strength)
    px=np.nan_to_num((strength-6.35)/1.35,nan=0.).clip(-3,3).astype('f')
    n=np.bincount(t,minlength=S).astype('f')
    yes=np.bincount(t[y>0],minlength=S).astype('f')
    count=np.bincount(t[observed],minlength=S)
    level=np.bincount(t[observed],weights=px[observed],minlength=S)
    prior=np.stack([np.log((n+4.)/(len(rows)-n+4.)),np.log((yes+3.)/(len(rows)-yes+3.)),
              np.log((yes+2.)/(n-yes+2.)),level/(8.+count)],1).astype('f')
    assert int(yes.sum())==453638 and len(i)==690642 and observed.sum()==536198
    info=data(archive,ORD,('q','eligible','related__late','incoming',
                     'earlier__raw_utility','earlier__raw_rank','earlier__raw_sign'))
    axis=info.pop('eligible');q=info.pop('q').astype('i8')
    np.testing.assert_array_equal(axis,d.eligible)
    np.testing.assert_array_equal(q,np.delete(np.arange(18324),15874))
    columns=np.column_stack(list(info.values()))
    idx=np.searchsorted(axis,columns)
    np.testing.assert_array_equal(axis[idx],columns)
    protein=d.material
    protein=((protein-protein.mean(0))/protein.std(0).clip(.001)).clip(-5.,5.).astype('f')
    return NS(i=i,t=t,y=y,px=px,observed=observed,prior=prior,n=len(rows),source=d.lig[rows],
        protein=protein,density=n,query=d.query[q],m=len(q),addresses=q,axis=axis,controls=idx)
def directions(d):
    i,t,y=d.i,d.t,d.y
    a=np.flatnonzero(y>0);w=np.flatnonzero(y<0)
    first=np.searchsorted(i[w],i[a]);n=np.searchsorted(i[w],i[a],'right')-first
    left=np.repeat(a,n)
    right=w[np.repeat(first-n.cumsum()+n,n)+np.arange(len(left))]
    assert len(left)==618819 and np.all(i[left]==i[right])and np.all(t[left]!=t[right])
    code=t[left]*S+t[right];dual=t[right]*S+t[left]
    assert digest(code)==VERIFY['paired']
    count=np.bincount(code,minlength=S*S)
    assert count[dual].sum()==11402180
    m=count[dual]>0
    owner=i[left[m]];a=t[left[m]];b=t[right[m]]
    key=code[m];rev=dual[m]
    address=np.argsort(key,kind='stable')
    start=np.searchsorted(key[address],rev)
    total=count[rev]
    assert (key[address[start]]==rev).all()and (key[address[start+total-1]]==rev).all()
    assert len(owner)==484690 and len(np.unique(owner))==47509
    assert len(np.unique(key))==81766 and np.all(np.diff(owner)>=0)
    return NS(i=owner,a=a,b=b,start=start,n=total,order=address,code=key,positive=left[m],weak=right[m])
def nearby(x,v,device,seed=602922):
    # A single opposite labelled counterpart cannot be selected using
    # receiver outcomes. For chemical cliff sensitivity, choose the most
    # similar among a fresh, fixed, uniform sample of up to twelve opposites.
    rng=np.random.default_rng(seed)
    n=len(v.i)
    picked=np.empty(n,'i8');strength=np.empty(n,'f')
    offsets=np.arange(12)
    bits=torch.as_tensor(np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1),device=device,dtype=torch.int32)
    for j in range(0,n,3072):
        sl=slice(j,j+3072);limit=v.n[sl,None]
        candidates=np.minimum((rng.random((len(limit),12))*limit).astype('i8'),limit-1)
        candidates=np.where(limit<=12,offsets%limit,candidates)
        addresses=v.order[v.start[sl,None]+candidates]
        rows=v.i[sl]
        assert np.all(rows[:,None]!=v.i[addresses])
        put=lambda a:torch.as_tensor(a,device=device,dtype=torch.long)
        lhs=x[put(rows)][:,None,[0,3]]
        rhs=x[put(v.i[addresses])][:,:,[0,3]]
        shared=bits[(lhs&rhs).long()].sum(3,dtype=torch.float32)
        total=bits[(lhs|rhs).long()].sum(3,dtype=torch.float32)
        relation=(shared/total.clamp_min(1.)).mean(2)
        score,nearest=relation.max(1)
        picked[sl]=addresses[np.arange(len(rows)),nearest.cpu().numpy()]
        strength[sl]=score.cpu().numpy()
    assert np.all(v.i!=v.i[picked])and np.all(v.a==v.b[picked])and np.all(v.b==v.a[picked])
    return picked,strength
def assemble(root,archive,fingerprint,device,cliff):
    d=roles(root,archive)
    assert sha(fingerprint)==LIGAND
    z=np.load(fingerprint,mmap_mode='r')
    put=lambda a,dtype=None:torch.as_tensor(a,device=device,dtype=dtype)
    fp=put(z[d.source],torch.uint8)
    candidates=directions(d)
    ptr=np.bincount(d.i,minlength=d.n)
    offset=ptr.cumsum()-ptr
    c=np.bincount(candidates.i,minlength=d.n)
    owners=np.flatnonzero(c)
    prospect=(c.cumsum()-c)[owners]
    query=put(d.query,torch.uint8)
    values=put(np.column_stack([d.t,d.y,d.px,d.observed]).astype('f'))
    fixed=None;chemistry={}
    if cliff:
        fixed,sim=nearby(fp,candidates,device)
        chemistry=dict(other=digest(fixed),strength=digest(sim),average=float(sim.mean()))
    v=candidates
    trace=dict(inputs=VERIFY,guard=CUSTODY,filter=SUBSET,controls=ORD,measured=PROFILE,
       labels=FILTER,chemistry=LIGAND,queries=digest(d.addresses),query_features=digest(d.query),
       active=int((d.y>0).sum()),weak=int((d.y<0).sum()),assays=len(d.y),molecules=d.n,
       quantitative=int(d.observed.sum()),pairs=618819,opposed=len(v.i),reversible=len(owners),
       unordered_receptor_pairs=len(np.unique(v.code))//2,comparisons=int(v.n.sum())//2,
       paired_ligands=digest(v.i),direction=digest(v.code),matched=chemistry,prior=digest(d.prior))
    log('paired',trace)
    return NS(fp=fp,query=query,addresses=d.addresses,axis=d.axis,controls=put(d.controls,torch.long),
      count=ptr,table=put(np.column_stack([offset,ptr]),torch.long),records=values,clinical=d.protein,
      m=d.n,density=d.density,prior=put(d.prior,torch.float32),trace=trace,owners=owners,
      offsets=prospect,degree=c[owners],pair=v,cliff=fixed)
def select(b,rng,n,cliff=False):
    q=rng.integers(len(b.owners),size=n)
    slot=b.offsets[q]+np.floor(rng.random(n)*b.degree[q]).astype('i8')
    v=b.pair
    reverse_slot=v.order[v.start[slot]+np.floor(rng.random(n)*v.n[slot]).astype('i8')]
    if cliff:reverse_slot=np.where(rng.random(n)<.80,b.cliff[slot],reverse_slot)
    assert np.all(v.i[slot]!=v.i[reverse_slot])
    assert np.all(v.a[slot]==v.b[reverse_slot])and np.all(v.b[slot]==v.a[reverse_slot])
    return np.concatenate([v.i[slot],v.i[reverse_slot]]),np.column_stack([v.a[slot],v.b[slot]])
def observations(b,ids,device):
    n=int(b.count[ids].sum())
    offsets,counts=b.table[torch.as_tensor(ids,device=device)].unbind(1)
    group=torch.repeat_interleave(torch.arange(len(ids),device=device),counts,output_size=n)
    origin=counts.cumsum(0)-counts
    addresses=torch.arange(n,device=device)+offsets[group]-origin[group]
    return NS(row=group,observed=b.records[addresses])
