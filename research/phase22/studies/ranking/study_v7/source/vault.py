"""Read immutable original-development inputs. Only this campaign's private directory is writable."""
import collections, csv, gc, hashlib, json, os, sys, time, shutil
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
L=Path(os.environ.get('AIGIS_CAMPAIGN_SOURCE',HERE.parents[1]))
ROOT=Path(os.environ['AIGIS_PRIVATE']).expanduser().resolve()
EARLY=ROOT/'phase18_2026-12-25/fixed'
MID=ROOT/'phase19_2026-12-26'
LATE=ROOT/'phase20_2026-12-28'
DEV=ROOT/'phase17_2026-12-20/core/rotation/development.npz'
OUT=Path(os.environ.get('RANKING22_OUTPUT', ROOT/'phase22_2026-12-29/ranking'))
ARCHIVE=OUT/'dt'
N=18324; FULL=21856; S=2117; P=2637; K=10
SLATES='f10dd2e5ee75e4e6a2f565808a285bbdbe8112e082e036673ae9eaa8619a79fa'
BANK='836f047c7e3cf0d5dbbe71568733d9bc41b43995e60e1b57c8c04c7ebf92ae3f'
OBS='68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73'
INDEP='a40c18eddea9ebc2febbabb80e34e0be70a3afe8abbb17d97c2841a961311780'
CPU='a63e621aca3a88c1942446b82141a90f9c59bb43d27da5aa8bbd6498987ec693'
JOINT='38e9c3573fe1ca2c06d440d5eeffd197e62e2bd6098f28bdf17bea730c7159c7'
OLDER='e6278c79e227bf67ffcdcdcebe47775fd7fb2beddb9f609f026f4508b3970fac'
PACK='4417ff744e955ff87bdcc1278ba3712f1523ce21fb6edd11b6dbf36d0a8bca59'
BIO='5bad6af12d4965073929c858e9571dfa5f0401496032dd3c948118ae2d5524cf'
EPISODES='6e3d935f66afdf20d34230c353de1d8fa3e4f43da9872d975c8db5ba51a74c02'
SEEN={}
Gi=2**30
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sig(a):return hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()
def check(f,h=None):
    assert f.is_file(),f
    if f not in SEEN:SEEN[f]=sha(f)
    if h and h!=SEEN[f]:raise RuntimeError('Unexpected digest: '+str(f))
    return f
def read(p,*keys):
    with np.load(p,allow_pickle=False)as z:return {k:z[k] for k in keys or z.files}
def file(p):return json.loads(p.read_text('utf8'))
def log(*v):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*v,flush=True)
def guard():
    assert __debug__
    if shutil.disk_usage(OUT).free<22.25*Gi:raise RuntimeError('low storage headroom')
def atomic(p,fn):
    guard();p.parent.mkdir(exist_ok=True,parents=True)
    assert p.resolve().is_relative_to(OUT.resolve())
    t=p.with_suffix(p.suffix+'.tmp'+str(os.getpid()))
    with t.open('wb')as s:fn(s)
    t.replace(p)
def simple(o):
    if isinstance(o,np.generic):return o.item()
    if isinstance(o,Path):return str(o)
    raise TypeError(type(o))
def report(p,obj):
    raw=(json.dumps(obj,default=simple,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()
    atomic(p,lambda f:f.write(raw))
def npz(p,**v):atomic(p,lambda f:np.savez_compressed(f,**v))
def take(x,idx):return np.take_along_axis(x,idx,axis=1)
def order(x,k=K):return np.argsort(-x,axis=1,kind='stable')[:,:k]
def eq(a,b):np.testing.assert_array_equal(a,b)
def checkorder(x,t):
    assert x.ndim==2 and x.shape[1]==K and np.isin(x,t).all()
    assert np.all(np.diff(np.sort(x,axis=1),axis=1)>0)
def roster():
    z=read(check(EARLY/'completion/slates.npz',SLATES),'fold','safe','eligible','groups')
    assert len(z['fold'])==N and z['safe'].sum()==18323 and not z['safe'][15874]
    assert len(z['eligible'])==S and np.all(np.diff(z['eligible'])>0)
    assert len(np.unique(np.stack((z['fold'],z['groups']),axis=1),axis=0))==np.unique(z['groups']).size
    return z
def train_only(k,z,ids):
    """Recover allowed outcomes only on the other three distinct roles."""
    v=read(check(EARLY/'bank_later.npz',OBS),'pos','neg','groups','fold','ok')
    for key in ('fold','groups'):eq(z[key],v[key])
    eq(z['eligible'],np.flatnonzero(v['ok']))
    train=z['safe']&(z['fold']!=k);test=z['fold']==k
    assert not np.intersect1d(z['groups'][train],z['groups'][test]).size
    sign=np.zeros((N,P),'i1')
    for key,sgn in [('pos',1),('neg',-1)]:
        known=v[key][train[v[key]//P]]
        assert not sign.flat[known].any();sign.flat[known]=sgn
    assert not sign[~train].any()
    return train,np.where(ids>=0,take(sign,ids),0).astype('i1'),(sign>0).sum(1).astype('i2')
def starts():
    z=roster();d=read(check(ARCHIVE/'orders.npz',INDEP),'q','related__late','incoming','earlier__late')
    eq(d['q'],np.flatnonzero(z['safe']))
    assert sig(d['related__late'])=='625310c9944400c4f0117b3745076735d0ea114d6d1b17d6f1043993738dcb71'
    old=read(check(MID/'independent/widereg/live/cpu.npz',CPU),'registered_dominance')['registered_dominance']
    outputs={}
    for tag,key in [('ind','related__late'),('base','incoming'),('adapt','earlier__late')]:
        a=old.copy();a[d['q']]=d[key];outputs[tag]=a
    path=LATE/'joint/adaptive'
    lock=file(check(path/'issued.json',JOINT));assert not lock['measurements']
    known={v['file']:v for v in lock['files'].values()}
    earlier=read(check(MID/'joint/ballot/early.npz',OLDER),'listed')['listed']
    jt=np.vstack([np.full((N,K),-1,'i2'),earlier])
    for k in range(4):
        p=path/(('whole_'if k!=3 else 'official_')+str(k)+'.npz')
        meta=known[sha(p)];u=read(check(p,meta['file']),'q','either')
        assert sig(u['q'])==meta['address'] and sig(u['either'])==meta['orders']['either']
        assert len(u['q'])==len(np.unique(u['q'])) and np.all(z['fold'][u['q']]==k)
        jt[u['q']]=u['either']
    outputs['joint']=jt
    for key,a in outputs.items():checkorder(a,z['eligible'])
    return outputs
def bags():
    """Signed local copies of the complete-library teacher-free neighbourhoods."""
    z=roster();idx=np.tile(np.arange(N)[:,None],(1,12));wt=np.zeros((N,12),'f')
    for k in range(4):
        u=read(check(MID/f'joint/ballot/edges{k}.npz'))
        q=u['q'];allow=u['eligible'];r=q[allow]
        eq(z['fold'][q],np.full(len(q),k));eq(np.diff(u['p']),allow.astype(int)*12)
        assert np.isin(u['i'],u['representatives']).all()and allow[u['i']].all()
        idx[r]=q[u['i'].reshape(len(r),12)]
        assert np.all(u['owners'][allow,None]!=u['owners'][u['i'].reshape(len(r),12)])
        wt[r]=u['w'].reshape(len(r),12)
    assert np.all(z['fold'][:,None]==z['fold'][idx]) and np.all(z['safe'][idx][wt>0])
    return idx,wt
def prepare():
    guard()
    assert not (OUT/'cache/ready.json').exists()
    sys.path.insert(0,str(L/'phase19_2026-12-26/independent'))
    import core19 as c
    assert c.R==ROOT and not c.HPC
    x,p=c.roster();s=starts();idx,wt=bags()
    log('verified',[(k,sig(v))for k,v in s.items()],'votes',wt.min(),wt.max())
    d=OUT/'cache';d.mkdir(parents=True,exist_ok=True)
    check(DEV,PACK);check(EARLY/'biology.npz',BIO);check(EARLY/'completion/episodes.npz',EPISODES)
    outputs={}
    for k in range(4):
        now=time.time();tag=f'base_{k}'
        lock=file(L/f'phase18_2026-12-25/fixed/reports/{tag}.json')['files']
        for f in [EARLY/(tag+'.npz'),EARLY/'cache'/(tag+'.npy')]:check(f,lock[f.name])
        base=read(EARLY/(tag+'.npz'),'ids','fold','group','names')
        eq(base['fold'],x['fold']);eq(base['group'],x['groups'])
        # The role-specific native tree never sees the omitted receiver's labels.
        out=d/f'role{k}.npy';tmp=out.with_suffix('.partial')
        y=np.lib.format.open_memmap(tmp,mode='w+',dtype='f2',shape=(N,72,204))
        cn=0;stats=[]
        for g in range(4):
            q,ids,z,names=c.routes(x,p,k,g)
            assert np.all(np.isfinite(z))
            selected=x['safe'][q]
            eq(ids[selected],base['ids'][q[selected],:72])
            cn+=len(q);stats.append([int(np.sum(np.abs(z)>60000)),z.min(),z.max()])
            check(Tpath(c.split(k,g),g),p[str(k)][g]['file'])
            y[q]=np.clip(z.transpose(1,2,0),-60000.,60000.).astype('f2')
            del q,ids,z;gc.collect()
        y.flush();del y;tmp.replace(out);outputs[out.name]=sha(out)
        assert cn==N
        log('completed',k,'range',stats,'seconds',round(time.time()-now,1))
    note={};roots=[(OUT,'phase22'),(ROOT,''),(L,'source')]
    for p,h in SEEN.items():
        for root,tag in roots:
            if p.is_relative_to(root):note['/'.join(t for t in (tag,p.relative_to(root).as_posix()) if t)]=h;break
    report(d/'ready.json',dict(n=cn,outputs=outputs,inputs=note,features=names,base=base['names'].tolist(),labels=False))
def Tpath(r,g):return ROOT/f'phase17_2026-12-20/core/rotation/nested/adapt_views/group{r}/fold{g}.npz'
if __name__=='__main__':prepare()
