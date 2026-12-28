"""Partial dependence of an already trained protein and drug model."""
from base20 import *
import shape20 as s
import gallery20 as gallery
import multiprocessing as mp

PARENT='f4168482a606974fc3983af3b48580f0a488d24caf1f7e6109707f92c0bea30e'
OUT=RUN/'profile_a'
TYPES={'intact':'shape','masked':'masked','shuffled':'permuted','sequence':'sequence','moved':'moved'}
METRIC=['absolute','mixed','within']

def project(a,b,w,mu,by_column):
    # The scoring design normalizes the product of each pair. Use matrix
    # operations to enumerate the Cartesian product without a 3-D tensor.
    a=a.astype('d');b=b.astype('d')
    left,right,cross=np.split(w,3)
    assert w.shape[0]==3*a.shape[1]
    base=-mu@w
    d=a@(.8*left)
    t=b@(.64*right)
    den=np.sqrt(np.maximum((a*a)@(b*b).T,0.)).clip(1.e-7)
    axis=0 if by_column else 1
    part=[]
    for k in range(w.shape[1]):
        q=(a*(1.34*cross[:,k]))@b.T
        q/=den
        part.append(q.mean(axis))
    result=base+np.column_stack(part)
    if by_column:
        result+=d.mean(0)+t
        positions=np.array([0,len(b)-1])
        for j in positions:
            v=(s.design(a,np.broadcast_to(b[j],a.shape))-mu)@w
            np.testing.assert_allclose(result[j],v.mean(0),rtol=1e-8,atol=1e-8)
    else:
        result+=d+t.mean(0)
        for i in [0,len(a)-1]:
            v=(s.design(np.broadcast_to(a[i],b.shape),b)-mu)@w
            np.testing.assert_allclose(result[i],v.mean(0),rtol=1e-8,atol=1e-8)
    return result

def worker(task):
    seed,c=task
    start=time.monotonic()
    name=f'{seed}_{c:02d}'
    z,_=DATA[seed]
    rec=RECORD[name]
    i,j=cut(z['fold'],c)
    disjoint(z,i,j)
    spec=dict(source=CODE,models=rec['model'],earlier=rec['forecast'],parent=PARENT,training=digest(i),
              excluded=digest(j),seed=seed,cell=c)
    dest=OUT/'parts'/(name+'.npz')
    card=dest.with_suffix('.json')
    if card.exists():
        result=get(card)
        assert result['spec']==spec
        gallery.verified(dest,result['forecast'])
        return result
    model=array(gallery.verified(s.MODELS/(name+'.npz'),rec['model']))
    old=array(gallery.verified(s.OUT/'blocks'/(name+'.npz'),rec['forecast']))
    np.testing.assert_array_equal(i,old['i']);np.testing.assert_array_equal(j,old['j'])
    orig=dict(zip(old['keys'].tolist(),old['values'].T,strict=True))
    d,t=z['drug'],z['t']
    di,ti=np.unique(d[i]),np.unique(t[i])
    dj,dback=np.unique(d[j],return_inverse=True);tj,tback=np.unique(t[j],return_inverse=True)
    output={}
    for slot,init in enumerate(s.SEEDS_LOCAL):
        rng=np.random.default_rng(init+seed*127+43*c)
        centres=rng.choice(i,s.CENTRES,replace=False)
        np.testing.assert_array_equal(centres,model[f'{slot}_centres'])
        ligand,assigned=s.chemicals(di,d[centres],rng)
        site,destinations=s.receptors(ti,t[centres],rng)
        np.testing.assert_array_equal(assigned,model[f'{slot}_chemicals'])
        np.testing.assert_array_equal(destinations,model[f'{slot}_proteins'])
        mol=ligand['shape']
        for key,alias in TYPES.items():
            prot=site['combined' if key=='intact' else alias]
            w=model[f'{slot}_{alias}_beta'];mu=model[f'{slot}_{alias}_centre']
            whole=(s.design(mol[d[j]],prot[t[j]])-mu)@w
            prior=np.column_stack([orig[f'{slot}_{alias}_{k}']for k in METRIC])
            np.testing.assert_allclose(whole,prior,rtol=1e-6,atol=2e-6)
            vertical=project(mol[di],prot[tj],w,mu,True)[tback.ravel()]
            horizontal=project(mol[dj],prot[ti],w,mu,False)[dback.ravel()]
            output[f'{slot}_{key}']=np.stack([prior,vertical,horizontal,prior-vertical-horizontal])
    save(dest,test=j,**output)
    result=dict(key=name,spec=spec,forecast=sha(dest),pairs=len(j),ligands=len(di),proteins=len(ti),
                combined=len(di)*len(tj)+len(dj)*len(ti),seconds=time.monotonic()-start)
    write(card,result)
    log('PROJECTION',name,result['combined'],round(result['seconds'],1))
    return result

def assemble(ledger):
    entries={r['key']:r for r in ledger}
    assert len(entries)==96
    results={}
    for seed,(z,older) in DATA.items():
        cols={k:np.full((4,len(z['y']),3),np.nan)for k in TYPES}
        for c in range(16):
            _,j=cut(z['fold'],c)
            name=f'{seed}_{c:02d}'
            obs=array(gallery.verified(OUT/'parts'/(name+'.npz'),entries[name]['forecast']))
            np.testing.assert_array_equal(obs['test'],j)
            for key,v in cols.items():
                assert np.isnan(v[:,j]).all()
                v[:,j]=np.mean([obs[f'{k}_{key}']for k in range(len(s.SEEDS_LOCAL))],axis=0)
        assert all(np.isfinite(v).all()for v in cols.values())
        support=older["wide"]
        bank=older["bank_integrated"]
        estimates=dict(older)
        effects=dict(ordered=cols['intact']-cols['shuffled'],
                     uncovered=cols['masked']-cols['shuffled'],
                     structural=cols['intact']-cols['masked'],
                     aligned=cols['intact']-cols['moved'],
                     compromise=.5*(cols['intact']+cols['masked'])-cols['shuffled'])
        for key,signal in {**cols,**effects}.items():
            term=signal[:,:,1]
            for v,heading in zip(term,['pair','protein','drug','residual'],strict=True):
                estimates[key+'_'+heading]=support+.50*v
        effect=effects['ordered'][1,:,1]
        np.testing.assert_allclose(bank+.5*effects['ordered'][0,:,1],older['only_difference'],atol=1e-6)
        masks=effects['uncovered'][1,:,1]
        core=cols['masked'][1,:,1]-cols['intact'][1,:,1]
        estimates.update(half_weight=support+.25*effect,unshrunk=support+effect,
            alternative=bank+.50*effect,conditional=older['conditional_mixture']+.50*effect,
            target_aware=older['protected_mix']+.50*effect,
            averaged=support+.25*effect+.25*masks,
            average_half=support+.125*(effect+masks),
            complement=support+.25*effect+.5*core,
            strict=support+.50*effects['ordered'][1,:,0],
            contrast=support+.50*effects['ordered'][1,:,2],
            combined=support+.25*effect+.25*(cols['masked'][0,:,1]-cols['intact'][0,:,1]),
            coverage=older['bank_aligned']+.5*effect)
        results[seed]=z,estimates
    sign_report(s.TAG,OUT,results,'ordered_protein',CODE,ledger,
                ['wide','bank_integrated','only_difference','ordered_pair','masked_protein','intact_protein',
                 'shuffled_protein','uncovered_protein','ordered_residual'])
    p=OUT/'report'/s.TAG
    table0={r['method']:r for r in csv.DictReader((p/'summary.tsv').open(),delimiter='\t')}
    for k in ('ordered','uncovered','aligned','structural','masked','shuffled','sequence','intact'):
        for j,m in [('protein','within_protein'),('drug','within_drug')]:
            a=float(table0[k+'_'+j][m]);b=float(table0['wide'][m])
            assert abs(a-b)<1e-8,(k,m,a,b)
    log('RANK INVARIANTS OK')

def main():
    global RECORD,DATA,CODE
    CODE={n:sha(ROOT/n)for n in ['dependence20.py','DEPENDENCE.md',*s.SOURCES]}
    s.BANK,DATA=s.load()
    parent=s.OUT/'report'/s.TAG
    v=gallery.record(parent/'verified.json',PARENT)
    for k,h in v['protocol'].items():
        gallery.verified(ROOT/k,h)
    X=array(gallery.verified(parent/'forecasts.npz',v['files']['forecasts.npz']))
    RECORD={q['key']:q for q in v['models']}
    for sd,(z,g)in DATA.items():
        np.testing.assert_array_equal(z['fold'],X['fold'+str(sd)])
        restored=dict(zip(X['names'].tolist(),X[str(sd)].T,strict=True))
        for k in g:
            np.testing.assert_allclose(g[k],restored[k],atol=1.e-7)
        for k in ('only_difference','add_shape','add_masked','add_permuted'):
            g[k]=restored[k]
    tasks=[(sd,c)for sd in SEEDS for c in range(16)]
    with ProcessPoolExecutor(max_workers=min(THREADS,22),mp_context=mp.get_context('fork')) as pool:
        ledger=list(pool.map(worker,tasks))
    assemble(ledger)
if __name__=='__main__':
    with threadpool_limits(1):
        main()
