"""Reconstruct unchanged grid, seal historical coefficient export and check the independent scorer."""
import gc,sys
import numpy as np
import seating_omit20 as alternative
from seating_omit20 import base
from seating_fit20 import registry,c,source,HOME,CACHE,WEIGHTS,DRAWS
from seating_source20 import prior
import seating_api20 as api
FILES=alternative.FILES+('seating_api20.py','seating_basis20.py')

def verify(stamp,keys):
    if len(keys)!=2*(DRAWS+2):raise ValueError('missing controls')
    h=base.provenance(stamp)
    controls={};models={};states={}
    for name in api.POPULATIONS:
        other=name=='omit'
        op='document'if other else name
        worker=alternative if other else base
        prefix='omit'if other else 'fit'
        population=alternative.selection(h)[0]if other else base.load(h,op)
        state=base.fit.design(population)
        signatures=[];weights=[]
        for j in range(2+DRAWS):
            path=WEIGHTS/f'{prefix}{j:02d}.json'
            claim=c.note(path,keys[j+other*(2+DRAWS)])
            if claim['source']!=c.code(worker.FILES)or claim['labels']or claim['registry']!=stamp or claim['slot']!=j:
                raise ValueError('model source')
            r=claim['summary'][op]
            if r['solution']['equations']>7.e-6 or r['projection']['maximum']>1.e-6:raise ArithmeticError('fit check')
            p=r['opportunity']
            if p['targets']or (j!=1 and (p['ligands']or p['groups'])):raise ValueError('shifted counts')
            b=c.read(c.pin(path.with_suffix('.npz'),claim['data']),op)[op]
            if b.shape!=(len(population.protein),256)or not np.isfinite(b).all():raise ArithmeticError('shape')
            signatures.append(p['news']);weights.append(b)
            controls[name+str(j)]={k:v for k,v in p.items()if k!='trace'}
        if len(set(signatures))!=len(signatures):raise ArithmeticError('repeated signs')
        models[name]=np.stack(weights)
        states[name]=dict(protein=state.protein,ligands=population.ids,slot=state.q,
             ptr=np.r_[0,state.tn.cumsum()].astype('i4'),support=state.tn.astype('i4'))
        c.eq(state.protein,population.protein)
        c.eq(state.ligand,population.ligand)
        del population,state,b,weights
        gc.collect()
    return models,states,controls

def prepare(stamp,keys):
    if (HOME/'release.json').exists():raise FileExistsError('release')
    models,states,proof=verify(stamp,keys)
    anchor=registry.earlier()
    c.eq(states['pooled']['protein'],anchor['cycle_donors'])
    err=float(abs(models['pooled'][0]-anchor['interaction']).max())
    if err>2.e-6:raise ArithmeticError('replay')
    ctx=source.setup()
    x=prior.record(ctx,'all')
    saved={key:x.params[key]for key in ('anchors','mu','scale','cholesky')}
    for pop in api.POPULATIONS:
        saved[pop+'_ids']=ctx.s['target'][states[pop]['protein']]
        saved[pop+'_weight']=models[pop][0]
    file=WEIGHTS/'responses.npz'
    token=c.store(file,saved,False)
    gp=api.Model(file,token)
    e=source.Engine(c.THREADS)
    chem=source.molecules(ctx)
    q=ctx.s['q']
    z=prior.retained.project(e,chem.fresh,x.params)
    if z.shape!=(c.SIZE,256)or not np.isfinite(z).all():raise ArithmeticError('query shape')
    n=np.r_[np.arange(23)[::-1],0,0,7,c.SIZE-1,61]
    gap=float(abs(gp.features(chem.fresh[n])-z[n]).max())
    for pop in api.POPULATIONS:
        ids,score=gp.score(chem.fresh[n],population=pop,approved=np.ones(len(n),bool))
        c.eq(ids,saved[pop+'_ids'])
        gap=max(gap,float(abs(score-z[n]@models[pop][0].T).max()))
        _,one=gp.score(chem.fresh[n[:1]],population=pop,approved=np.ones(1,bool))
        gap=max(gap,float(abs(one-score[:1]).max()))
    if gap>1.e-10:raise ArithmeticError('portable prediction')
    try:gp.score(chem.fresh[:1],approved=np.array([False]))
    except ValueError:pass
    else:raise ArithmeticError('unscreened query')
    # The dense 20-way scores are linear in z and the fixed coefficients.
    # Save their factors without reading the query outcome addresses.
    evidence=dict(q=q,eligible=ctx.s['target'],component=ctx.s['component'],features=z)
    for pop in api.POPULATIONS:
        evidence[pop+'_coefs']=models[pop]
        for k,v in states[pop].items():evidence[pop+'_'+k]=v
    key=c.store(CACHE/'projection.npz',evidence,False)
    locked=c.save(HOME/'release.json',dict(source=c.code(FILES),registered=stamp,models=keys,
        projection=key,terms={k:c.sig(v)for k,v in evidence.items()},parameters=token,
        scores=proof,rows=c.sig(q),eligibility=c.sig(ctx.s['target']),maximum=gap,
        earlier=err,duplicate_probe=len(n),labels=False))
    c.log('OBSERVATION TERMS',locked,token,len(n),gap,err)
if __name__=='__main__':
    with c.threadpool_limits(limits=1):prepare(sys.argv[1],sys.argv[2:])
