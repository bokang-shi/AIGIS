"""Strictly earlier 2024 training addresses and a separate, closed 2025 scoring roster."""
from pathlib import Path
from types import SimpleNamespace as NS
import json,hashlib,os,time,sys
import numpy as np

# Production and all parent releases are read-only. Compute requires scheduled CX3 resources.
START=time.time()
SRC=Path(__file__).resolve().parent
TIER='supported_a'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
CLOCK='771d32658ac96b7659784dd7c0e2400cf9f8160b360d2ddf5787a8047c603271'
LABELS='3209b7d0f3ca6aa150bdee63f91b166fc107caada6f2518a7fe045019eca65e8'
ROWS='2284969cdb93301ef090b4a15ac47b740c7117220399424e8ea3e938973fc55c'
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
QHASH='4e92b86890e8135c536a9825b56b70347109680e5c1ed06d2693f9f527f077fc'
INDEX='57c9a4b18ecabe3c93f7c2f423b5b43ce827e158ee88e3f7d57bf88a98ac25fe'
DATA={
 'timeline':('workstation/registry/forward_union/chronology.npz',CLOCK),
 'past':('workstation/registry/forward_union/earlier.json','c7f943a2d4e9172c1892688854079f50a93969dc7491289e5981a55fba718e3e'),
 'roles':('workstation/renewal/update.npz','796087937a9696b92584af627fcd38f1242ecff8bb888f3f5e6e10c13efce9e2'),
 'sets':('workstation/renewal/queries.npz','7d8c9a058bcc690434cdf2b778bd727faea5c60c2871cb21966f8253d2479cf7'),
 'neighbors':('workstation/renewal/neighbour.npz','0a077740ac419fa629abed71be0cbf1d1862eb906b307a44db6d38def8722a91'),
 'early':('workstation/residual/early.npz','b87f48cd394d5c3b4eeabb6eba1e3c9388bbabc4ee99a866b4403312824febd8'),
 'recent':('workstation/residual/recent.npz','c9e158ab88d92db6d32b600498c361660a0521033cb27661d0501c70c8a01796'),
 'orders':('workstation/residual/expanded.npz','5c98e08980da784d56bacc28b2d22a8f377e00c0c805145645569043243b5029'),
 'panel':('inputs/evaluation/supported_late.npz',QHASH),
 'chem':('inputs/evaluation/supported_late_features.npz','1961634b30745257e62eb27be3a2ea7f5473de07516784c223355177c133489b'),
 'guard':('inputs/evaluation/publication_guard18.npz',GUARD),
 'axis':('inputs/registry/full/axis.npz','e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad'),
 'earlier':('workstation/registry/dates_plus/reference.npz','0357a257b37c1a7f36a5f666ab64217b52558e93adeab51e341de598f130142d'),
 'studies':('BIO/inputs/study.npz','02a2e89223c67ba927c736d4a6ae8b35a308f22e463ed6d98656ffef2ab1ffd1'),
 'archive':('inputs/chemistry/nov2023/annotation23.npz','87989ad370a8c5d6c370eb4f566a743f800cf0d872fa25c80a73d870cd085a74')}
def environment():
    assert __debug__ and 'PBS_JOBID'in os.environ
    root=Path(os.environ['RUN'])
    old=Path(os.environ['XVIII'])
    bio=Path(os.environ['BIO'])
    assert root.resolve()!=old.resolve()
    dest=root/'results'/'transfer'/TIER
    models=root/'models'/'transfer'/TIER
    for path in (dest,models):path.mkdir(exist_ok=True,parents=True)
    return NS(output=dest,models=models,root=root,old=old,bio=bio,
              pretrained=root/'inputs/transfer/seq/portable',threads=int(os.environ['THREADS']),
              slot=int(os.environ.get('SLOT','1')))
def say(*items):print(round(time.time()-START,2),*items,flush=True)
def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def sig(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def verified(path,key):
    found=sha(path)
    if found!=key:raise ValueError(('changed source',str(path),found,key))
    return path
def source(cfg,key):
    name,digest=DATA[key]
    top=cfg.bio if name.startswith('BIO/')else cfg.old
    return verified(top/name.removeprefix('BIO/'),digest)
def pin(path,key):return json.loads(verified(path,key).read_text('utf-8'))
def npfile(path,fields):
    with np.load(path,allow_pickle=False)as f:
        return NS(**{k:f[k]for k in fields.split()})
def get(cfg,name,fields):
    return npfile(source(cfg,name),fields)
def partial(path):
    return path.with_name(path.name+'.partial.'+str(os.getpid()))
def write(path,op):
    p=partial(path)
    op(p)
    if path.exists():
        if sha(p)!=sha(path):raise RuntimeError(('immutable',str(path)))
        p.unlink()
    else:p.replace(path)
    return sha(path)
def store(path,**items):
    def action(p):
        with p.open('wb')as f:np.savez(f,**items)
    return write(path,action)
def note(path,item):
    def convert(x):
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x))
    data=json.dumps(item,allow_nan=False,indent=1,sort_keys=True,default=convert)+'\n'
    return write(path,lambda p:p.write_text(data,encoding='utf8'))
def equal(x,y,what):
    if not np.array_equal(x,y):raise ValueError(what)

def years(cfg):
    c=get(cfg,'timeline','arm origin first last train test component train_group supported_late_address supported_late_global_row')
    assert np.array_equal(c.train,(c.first==2024)&(c.last==2024))
    assert np.all((c.first[c.test]==2025)&(c.last[c.test]==2025))
    assert not np.intersect1d(c.component[c.first==2024],c.component[c.test]).size
    assert (~c.arm&c.train).sum()==20881 and (~c.arm&c.test).sum()==21470
    assert (c.arm&c.test).sum()==471 and c.train.sum()==22294
    return c

def earlier_labels(cfg,c):
    # Restrict report keys, chronology and identity safeguards before opening signs.
    addr=c.supported_late_address
    g=c.supported_late_global_row
    rows=np.flatnonzero(c.train&~c.arm)
    assert len(addr)==25984 and np.all(np.diff(addr)>0)
    equal(np.unique(g),rows,'historical enrollment')
    inp=source(cfg,'panel')
    q=npfile(inp,'q t year first last q_year_max report_doc report_pair report_year report_ep')
    v=get(cfg,'guard','conservative_supported_late_query_keep conservative_supported_late_pair_keep conservative_supported_late_report_keep')
    assert v.conservative_supported_late_query_keep[c.origin[rows]].all()
    assert v.conservative_supported_late_pair_keep[addr].all()
    equal(q.q[addr],c.origin[g],'candidate chemistry registration')
    flag=np.isin(q.report_pair,addr)
    for field in (q.year[c.origin[g]],q.q_year_max[c.origin[g]],q.first[addr],q.last[addr],q.report_year[flag]):
        assert (field==2024).all()
    keep=flag&v.conservative_supported_late_report_keep
    equal(np.unique(q.report_pair[keep]),addr,'earlier report veto')
    expected=json.loads(source(cfg,'past').read_text())['training']['supported_late']
    assert expected['labels']==LABELS and expected['active']==21487 and expected['weak']==4497
    t=q.t[addr].astype('i4')
    with np.load(inp,allow_pickle=False)as f:y=f['y'][addr].astype('i1')
    assert sig(np.column_stack((g,t,y)).astype('i4'))==LABELS
    assert y.sum()==21487 and (y==0).sum()==4497
    query=np.searchsorted(rows,g)
    assert len(np.unique(query.astype('i8')*20429+t))==len(addr)
    # Exchange measurement sign only within a receptor, publication and endpoint;
    # leave multiply assigned endpoints unchanged.
    pair=np.searchsorted(addr,q.report_pair[keep])
    endpoint=np.unique(q.report_ep[keep],return_inverse=True)[1].ravel()
    triples=np.unique(np.column_stack((pair,q.report_doc[keep],endpoint)),axis=0)
    single=triples[np.bincount(triples[:,0])[triples[:,0]]==1]
    p=single[:,0]
    grp=np.unique(np.column_stack((t[p],single[:,1:])),axis=0,return_inverse=True)[1].ravel()
    order=np.argsort(grp,kind='stable')
    alt=y.copy();rng=np.random.default_rng(119743)
    for block in np.split(p[order],np.where(np.diff(grp[order]))[0]+1):
        if y[block].min()!=y[block].max():alt[block]=y[rng.permutation(block)]
    assert int((alt!=y).sum())==3726
    return NS(q=query,t=t,y=y,swap=alt,groups=c.train_group[rows])

def earlier_assays(cfg,targets):
    q=get(cfg,'earlier','tr guard')
    assert str(q.guard)==GUARD
    address=q.tr
    assert len(address)==328301
    guard=get(cfg,'guard','conservative_keep17 conservative_veto_chem17')
    assert guard.conservative_keep17[address].all()and guard.conservative_veto_chem17[address].all()
    table=source(cfg,'studies')
    axis=get(cfg,'axis','legacy_to_row axis_sha256')
    assert str(axis.axis_sha256)==AXIS
    with np.load(table,allow_pickle=False)as f:
        t=axis.legacy_to_row[f['t'][address]]
        i=f['i'][address]
        docs=f['doc'][address]
        assert t.min()>=0 and np.array_equal(np.unique(t),targets)
        y=f['y'][address].astype('i1')
    assert np.isin(y,[0,1]).all()
    return NS(q=i,t=np.searchsorted(targets,t),y=y,doc=docs,pin=sig(address))

def roster(cfg):
    c=years(cfg);train=earlier_labels(cfg,c)
    order=np.r_[np.flatnonzero(c.train),np.flatnonzero(c.test)]
    keep=~c.arm[order];row=order[keep];idx=c.origin[row];n=20881
    assay=get(cfg,'roles','known')
    known=assay.known.astype(bool);targets=np.flatnonzero(known)
    assert len(targets)==1593 and known[train.t].all()
    q=get(cfg,'sets','row slate fold packed train_group train_cluster group')
    equal(q.row,order,'timeline')
    equal(q.group,c.component[order],'component')
    fold=q.fold[keep]
    assert (fold[:n]>=0).all()and (fold[n:]==-1).all()
    assert np.unique(fold[:n]).size==7
    for value in (train.groups,q.train_cluster[~c.arm[order[:22294]]]):
        assert np.unique(np.column_stack((value,fold[:n])),axis=0).shape[0]==np.unique(value).size
    orig=q.slate[keep].astype('i4');packed=q.packed[keep]
    assert orig.shape==(len(row),5,10)
    panel=get(cfg,'panel','five')
    equal(panel.five[idx],packed,'archived chemistry')
    inp=get(cfg,'chem','molecule valid panel_sha256')
    assert str(inp.panel_sha256)==QHASH and inp.valid[idx].all()
    chem=inp.molecule[idx].astype('f4')
    del panel,inp
    src=get(cfg,'neighbors','real_id real_feature')
    ids=src.real_id[keep].astype('i4');x=src.real_feature[keep].astype('f4')/2048.
    equal(ids[:,:10],orig[:,0],'initial proposal')
    assert ids.shape==(len(row),18)and x.shape==(*ids.shape,11)
    assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
    past,new=[get(cfg,k,'row ids x veto')for k in ('early','recent')]
    for old in (past,new):
        equal(old.row,order,'evidence timeline')
        equal(old.ids[keep],ids,'evidence addresses')
    veto=past.veto[keep].any(1)|new.veto[keep].any(1)
    assert past.veto[22294:].any(1).sum()==75 and not new.veto[22294:].any()
    improved=get(cfg,'orders','row early__conditional')
    equal(improved.row,np.flatnonzero(c.test),'historical response timeline')
    start=improved.early__conditional[~c.arm[improved.row]].astype('i4')
    assert np.all((start[:,:,None]==ids[n:,None]).any(2))
    assert np.all(np.diff(np.sort(start,axis=1),axis=1)>0)
    earlier=earlier_assays(cfg,targets)
    say('timeline',len(row),len(train.y),int(np.sum(veto)),len(earlier.q),len(targets))
    return NS(n=n,row=row,origin=idx,historical=earlier,train=train,fold=fold,
       known=known,targets=targets,packed=packed,molecule=chem,portfolio=orig,ids=ids,raw=x,
       past=past.x[keep].astype('f4'),new=new.x[keep].astype('f4'),veto=veto,start=start,
       group=c.component[row],clusters=q.train_cluster[~c.arm[order[:22294]]])

if __name__=='__main__':
    c=environment()
    r=roster(c)
    print('ROSTER VALIDATED',r.row.shape,r.past.shape,r.new.shape,r.known.sum(),sig(r.row),sig(r.start))
