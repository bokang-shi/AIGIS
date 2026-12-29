"""Integrate over historical response landmarks and conditional panel definitions."""
from base20 import *
import regime20 as r
import regime_margins20 as ref
import multiprocessing as mp

OUT=RUN/'integration_a'
MODEL=Path(os.environ['XX'])/'models/crossed/integration_a'
TAG='bindingdb'
MARGINS='1da69e68ce45cfce68a49db84ea109a7a8a1ca88bc9a0546e6e7df3b8ae341cd'
STARTS=(49979,56417,64499,79039,83537,91771)
def worker(task):
    sd,c=task
    z,_=DATA[sd]
    i,j=cut(z['fold'],c)
    disjoint(z,i,j)
    name=f'{sd}_{c:02d}'
    obs=OUT/'fits'/(name+'.npz')
    params=MODEL/(name+'.npz')
    cert=obs.with_suffix('.json')
    y=z['y'][i].astype(int)
    assert np.array_equal(y,z['y'][i]) and set(y)=={0,1}
    spec=dict(axes=AXES,training=digest(i),test=digest(j),response=digest(y),sd=int(sd),cell=c,
              code=CODE,seeds=list(STARTS),prior=MARGINS)
    if cert.exists():
        result=get(cert)
        assert result['spec']==spec and sha(obs)==result['forecast'] and sha(params)==result['model']
        return result
    draw=r.strata(z,i,0)
    init=sd*211+c*503
    detail={}; weights={'train':i,**draw};scores={}
    start=time.monotonic()
    def fit(key,x,reg,penalty=2.5):
        v,w,m=r.regime(len(j),x,reg,y,np.ones(len(y)),penalty)
        for k,wt in w.items():weights[key+'__'+k]=wt
        detail[key]=m
        scores[key]=v['composition']
    for t,u in enumerate(STARTS):
        seed=init+u
        drug,protein,other,points=r.view(z,i,j,seed)
        for k,a in points.items():weights[f'{t}_{k}']=a
        row=np.arange(len(y));rng=np.random.default_rng(seed+8731)
        for k in (0,1):row[y==k]=rng.permutation(row[y==k])
        weights[f'{t}_row']=row
        a=r.cross(drug,protein)
        b=r.cross(drug,other)
        # An additive panel model can still carry nonlinear sign interactions through marginalisation.
        additive=np.column_stack([drug,protein])
        stack=np.column_stack((drug,.46*protein,.36*r.normal(drug*protein)))
        for g,v in draw.items():
            fit(f'{t}_{g}',a,v)
            fit(f'{t}_{g}_swap',b,v)
            fit(f'{t}_{g}_mixed',stack,v)
            fit(f'{t}_{g}_add',additive,v)
            fit(f'{t}_{g}_chem',drug,v)
            if t<3:
                fit(f'{t}_{g}_rescale',a,v,6.)
                fit(f'{t}_{g}_flex',a,v,1.25)
                fit(f'{t}_{g}_shuf',a,v[row])
                assert detail[f'{t}_{g}']['counts']==detail[f'{t}_{g}_shuf']['counts']
    assert len(detail)==117 and all(np.isfinite(x).all()for x in scores.values())
    save(params,**weights)
    save(obs,key=np.array(list(scores)),values=np.column_stack(list(scores.values())),train=i,test=j)
    result=dict(key=name,model=sha(params),forecast=sha(obs),spec=spec,n=len(i),q=len(j),fits=len(detail),
                largest_derivative=max(d['max_abs'] for d in detail.values()),seconds=time.monotonic()-start)
    write(cert,result)
    log('FITTED',name,len(detail),round(result['seconds'],2),result['largest_derivative'])
    return result

def blend(a):
    def mean(s='',g=r.GAMMA,k=6):
        return .5*np.mean([a[f'{t}_{name}'+s]for name in g for t in range(k)],axis=0)
    real=mean();null=mean('_swap')
    stable=mean('_mixed');chem=mean('_chem')
    # A new drug's score may depend on selection and annotation. Attenuate the identity-specific component.
    mid=(real+null)*.5
    conservative=.5*(stable+mid)
    d=dict(integrated=mid,aligned=real,counterfactual=null,attenuate=stable,
           regular=conservative,chemical=chem,additive=mean('_add'),rescaled=mean('_rescale',k=3),
           weak_prior=mean('_flex',k=3),permuted=mean('_shuf',k=3),negative=-mid)
    for g in r.GAMMA:
        d[g]=.5*(mean(g=[g])+mean('_swap',g=[g]))
    for t in range(6):
        d[f'run_{t}']=.5*np.mean([a[f'{t}_{g}'+s]for s in ('','_swap')for g in r.GAMMA],axis=0)
    return d
def evaluate_models(ledger):
    records={r0['key']:r0 for r0 in ledger}
    assert len(records)==96
    data={}
    for sd,(z,p)in DATA.items():
        columns={}
        for c in range(16):
            key=f'{sd}_{c:02d}';i,j=cut(z['fold'],c)
            v=array(ref.pin_file(OUT/'fits'/(key+'.npz'),records[key]['forecast']))
            np.testing.assert_array_equal(i,v['train']);np.testing.assert_array_equal(j,v['test'])
            v0=blend(dict(zip(v['key'].tolist(),v['values'].T,strict=True)))
            for n,x in v0.items():
                if n not in columns:columns[n]=np.full(len(z['y']),np.nan)
                assert np.isnan(columns[n][j]).all()
                columns[n][j]=x
        assert all(np.isfinite(t).all() for t in columns.values())
        g={k:p[k]for k in ('initial','reference','midpoint','point_base','aligned_independent',
                             'aligned_both_conditional','marginal_gain','partial_mix','neighbour','receptor_swap')}
        support=g['aligned_independent']
        conditional=g['aligned_both_conditional']
        for k,x in columns.items():g['bank_'+k]=support+x
        prior=columns['integrated']
        g.update(balanced_mixture=support+.5*prior+.5*(p['neighbour']-support),
                 conditional_mixture=conditional+prior,
                 protected_mix=.74*support+.26*conditional+prior,
                 partial_correct=support+prior+.5*(p['real_drug']-p['marginal_gain']),
                 shifted=support+prior+.5*(p['neighbour']-support),
                 separate=support+columns['chemical']+.5*(prior-columns['attenuate']),
                 wide=support+1.5*prior,conservative=support+.5*prior,
                 mixed_adjustment=support+columns['regular']+.5*(p['neighbour']-columns['chemical']-support))
        data[sd]=(z,g)
    sign_report(TAG,OUT,data,'bank_integrated',CODE,ledger,
        ['aligned_independent','marginal_gain','bank_aligned','bank_counterfactual','bank_permuted','partial_mix'])
def read():
    data,_=ref.read()
    path=ref.HERE/'report'/TAG
    v=get(ref.pin_file(path/'verified.json',MARGINS))
    for f,h in v['protocol'].items():ref.pin_file(ROOT/f,h)
    q=array(ref.pin_file(path/'forecasts.npz',v['files']['forecasts.npz']))
    for sd,(z,terms)in data.items():
        np.testing.assert_array_equal(z['fold'],q['fold'+str(sd)])
        s=dict(zip(q['names'].tolist(),q[str(sd)].T,strict=True))
        np.testing.assert_allclose(terms['marginal_gain'],s['marginal_gain'],atol=1e-6)
        terms.update(s)
    return data
def main():
    global DATA,AXES,CODE
    DATA=read()
    CODE={k:sha(ROOT/k)for k in ['regime20.py','regime_margins20.py','integrate20.py','INTEGRATE.md','base20.py','score20.py']}
    r.A,AXES=views(TAG,[*r.DRUG,*r.PROTEIN])
    tasks=[(sd,c)for sd in SEEDS for c in range(16)]
    with ProcessPoolExecutor(max_workers=min(THREADS,22),mp_context=mp.get_context('fork'))as pool:
        ledger=list(pool.map(worker,tasks))
    evaluate_models(ledger)
if __name__=='__main__':
    with threadpool_limits(1):main()
