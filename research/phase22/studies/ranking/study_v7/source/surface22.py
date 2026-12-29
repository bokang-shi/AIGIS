"""Sequence, domain and matched cavity contextual features for the original axis.

Cavity positions denote structural hypotheses. The matched controls pool
the same numbers of uniformly sampled residues on the same sequences.
Every available accession and sequence SHA is checked. Missing structural
coverage produces zero transport, never a negative assay response.
"""
from vault import *
from types import SimpleNamespace as NS
REG=EARLY.parent/'registry/full'
PINS={'axis.npz':'e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad',
 'regions.json':'b151794bd43ccd94f887558b3515687f2662b223798332c4fc00a9569130c14c',
 'esm.json':'dc7a1e957ded3aa2331b726751c8bc2a967a151c893eb7e0352d59880e11a5fd',
 'cavity.json':'52f1c6288c8a442f3f06bb71797976307e892f23191b8e71438fe47a6e939d76'}
RESULT=OUT/'surface'
def registry():
    z=read(check(REG/'axis.npz',PINS['axis.npz']),'legacy_to_row','legacy_acc','legacy_ok',
           'legacy_seq_group','legacy_seq_sha256','acc','seq_sha256','axis_sha256')
    eligible=roster()['eligible'];eq(np.flatnonzero(z['legacy_ok']),eligible)
    addr=z['legacy_to_row'][eligible];covered=addr>=0
    assert covered.sum()==2111
    eq(z['legacy_acc'][eligible[covered]],z['acc'][addr[covered]])
    eq(z['legacy_seq_sha256'][eligible[covered]],z['seq_sha256'][addr[covered]])
    paths={}
    for name in ('regions.json','esm.json','cavity.json'):
        d=file(check(REG/name,PINS[name]))
        assert str(z['axis_sha256'])==d['axis_sha256']
        for k,a in d['outputs'].items():paths[Path(k).name]=a['sha256']
    p=read(check(REG/'esm_cavity.npz',paths['esm_cavity.npz']),'mask','axis_sha256','count','control_overlap','layer')
    m=read(check(REG/'esm_regions.npz',paths['esm_regions.npz']),'domain_mask','axis_sha256','layers')
    for x in (m,p):eq(x['axis_sha256'],z['axis_sha256'])
    eq(m['layers'],np.array([16,24,33]))
    assert int(p['layer'])==33
    slots=p['mask'][addr]&covered[:,None]
    t=p['count'][addr][slots];u=p['control_overlap'][addr][slots]
    assert t.min()>0 and u.max()<=t.max()and np.all(u<=t)
    domain=m['domain_mask'][addr]&covered
    summary=dict(mapped=covered.sum(),proteins=S,domains=domain.sum(),cavities=slots.sum(0).tolist(),
        positions=t.sum(),overlap=u.sum(),receptors=slots.any(1).sum(),axis=str(z['axis_sha256']),
        control='Uniform positions on the same sequence, matched by slot counts, seed 184771.')
    return NS(id=eligible,addr=addr,covered=covered,slots=slots,domain=domain,paths=paths,summary=summary)
def load(v,k):
    name=k+'.npy'
    bank=np.load(check(REG/name,v.paths[name]),mmap_mode='r')
    assert bank.ndim==3 and bank.shape[0]==20429 and bank.shape[-1]==1280 and bank.dtype==np.float16
    x=bank[v.addr].astype('f');x[~v.covered]=0.
    assert np.isfinite(x).all()
    seen={'esm':v.covered,'esm_domain':v.domain,'esm_cavity':v.slots,'esm_cavity_control':v.slots}[k]
    expected=seen if seen.ndim==2 else np.repeat(seen[:,None],3,axis=1)
    eq((x!=0).any(2),expected)
    return x
def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1.e-7)
def scale(x,mask):
    y=np.where(mask[:,None],x-x[mask].mean(0),0.)
    return normalize(y)
def emissions(v,channel):
    seq=load(v,'esm')
    if channel=='esm':
        for j in range(3):yield scale(seq[:,j],v.covered)
    elif channel in ('domain','domain_delta'):
        d=load(v,'esm_domain')
        for j in range(3):yield scale(d[:,j]-seq[:,j]if channel.endswith('_delta')else d[:,j],v.domain)
    else:
        assert channel in ('cavity','random','cavity_delta','random_delta')
        d=load(v,'esm_cavity' if channel.startswith('cavity')else 'esm_cavity_control')
        # Subtract the global contextual average before mask-aware centring.
        if channel.endswith('_delta'):d=d-seq[:,2:3]
        offset=d[v.slots].mean(0)
        d=normalize(np.where(v.slots[:,:,None],d-offset,0.))
        for j in range(4):yield d[:,j]
def self_kernel(x):
    return x@x.T
def bag_kernel(x):
    # Unordered average and a symmetric best-match kernel, no receptor ID.
    m,n,d=x.shape
    mean=normalize(x.mean(1))
    average=self_kernel(mean)
    present=(x!=0).any(2)
    nearest=np.zeros((m,m),'f')
    for lo in range(0,m,192):
        section=slice(lo,lo+192)
        sims=(x[section].reshape(-1,d)@x.reshape(-1,d).T).reshape(-1,n,m,n)
        sims=np.where(present[None,None],sims,-1.)
        best=np.where(present[section][:,:,None],sims.max(3),0.)
        nearest[section]=best.sum(1)/present[section].sum(1,keepdims=True).clip(1)
    nearest[:,~present.any(1)]=0.
    return average,(nearest+nearest.T)*.5
def receptor_kernels(v):
    for k in ('esm','domain','domain_delta','cavity','random','cavity_delta','random_delta'):
        arrays=list(emissions(v,k))
        if len(arrays)==3:
            y=sum(map(self_kernel,arrays))/3.
            yield k,y
        else:
            a,b=bag_kernel(np.stack(arrays,1))
            yield k,a
            yield k+'_best',b
        del arrays
    for feature in ('seq','esm','family','mf','pathway','physical'):
        m=read(check(EARLY/'biology.npz',BIO),feature)[feature]
        x=m[v.id[:,None],v.id].astype('f')
        y=np.clip(.5*(x+x.T),0.,1.)
        np.fill_diagonal(y,1.)
        yield 'old_'+feature,y
def build():
    v=registry()
    d={}
    for k,m in receptor_kernels(v):
        assert m.shape==(S,S)and np.isfinite(m).all()and np.allclose(m,m.T,rtol=1.e-4,atol=1.e-4)
        p=RESULT/(k+'.npy')
        if not p.exists():atomic(p,lambda f:np.save(f,m.astype('f2')))
        else:eq(np.load(p,mmap_mode='r'),m.astype('f2'))
        d[k]=sha(p)
        log('surface',k,float(m.min()),float(m.max()))
    report(RESULT/'bank.json',dict(script=sha(Path(__file__)),old=BIO,axis=PINS,files=d,summary=v.summary,roster=sig(v.id)))
if __name__=='__main__':build()
