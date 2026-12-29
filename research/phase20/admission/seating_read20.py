"""Frozen sign comparisons. Never infer an outcome at an unmeasured address."""
import sys,csv,gc
import numpy as np
from types import SimpleNamespace as NS
import seating_basis20 as frozen
from seating_basis20 import c,source,CACHE,WEIGHTS,HOME,api,DRAWS
import seating_pairs20 as tests
from seating_pairs20 import met
from family_metrics20 import bench
FILES=frozen.FILES+('SEATING_READ.md','paired_assess20.py','family_metrics20.py',
                      'seating_pairs20.py','seating_read20.py')
OUT=HOME/'study'

def data(stamp):
    h=c.note(HOME/'release.json',stamp)
    if h['labels']or h['source']!=c.code(frozen.FILES)or len(h['models'])!=2*(2+DRAWS):raise ValueError('release')
    if h['maximum']>1.e-10 or h['earlier']>2.e-6:raise ArithmeticError('drift')
    x=c.read(c.pin(CACHE/'projection.npz',h['projection']))
    if h['terms']!={key:c.sig(v)for key,v in x.items()}:raise ValueError('declared scores')
    model=api.Model(WEIGHTS/'responses.npz',h['parameters'])
    c.eq(x['q'],np.delete(np.arange(c.N),15874))
    for name in api.POPULATIONS:
        c.eq(model.p[name+'_ids'],x['eligible'][x[name+'_protein']])
        c.eq(model.p[name+'_weight'],x[name+'_coefs'][0])
    return h,x

def similarity(chem,block,local,which,engine):
    ref=np.ascontiguousarray(chem.earlier[block.ligands,0])
    fp=np.ascontiguousarray(chem.fresh[local,0])
    result=np.full(len(local),np.nan,'d')
    tested=0
    def repeat(v):
        return np.ascontiguousarray(np.repeat(v[:,None,:],5,axis=1))
    for j in np.unique(which):
        query=np.flatnonzero(which==j)
        reference=block.slot[block.ptr[j]:block.ptr[j+1]]
        if not len(reference)or np.unique(reference).size!=len(reference):raise ArithmeticError('history')
        r=repeat(ref[reference])
        for lo in range(0,len(query),256):
            idx=query[lo:lo+256]
            scores=engine.gram(repeat(fp[idx]),r)
            if tested<32:
                overlap=np.unpackbits(fp[idx[0]]&ref[reference],axis=1).sum(1)
                total=np.unpackbits(fp[idx[0]]|ref[reference],axis=1).sum(1)
                np.testing.assert_allclose(overlap/total.clip(1),scores[0],atol=1.e-12,rtol=0)
                tested+=1
            result[idx]=scores.max(1)
    if not np.isfinite(result).all()or result.min()<0 or result.max()>=.9999999999:
        raise ArithmeticError('primary historical identity')
    if tested!=32:raise ArithmeticError('insufficient pairs')
    return np.round(result,10)

def confirm(chem,uid,x,ev,pop,e):
    d=NS(**{key[len(pop)+1:]:v for key,v in x.items()if key.startswith(pop+'_')})
    membership=np.isin(ev.t,d.protein)
    i=uid[membership];t=ev.t[membership];j=np.searchsorted(d.protein,t)
    c.eq(d.protein[j],t)
    if len(d.coefs)!=DRAWS+2 or (d.support<=0).any():raise ValueError('support')
    c.eq(np.diff(d.ptr),d.support)
    estimate=np.empty((len(i),len(d.coefs)),'d')
    for start in range(0,len(i),512):
        sl=slice(start,start+512)
        estimate[sl]=np.einsum('iq,jiq->ij',x['features'][i[sl]],d.coefs[:,j[sl]],optimize=False)
    if not np.isfinite(estimate).all():raise ArithmeticError('bad estimates')
    near=similarity(chem,d,i,j,e)
    return NS(q=ev.q[membership],t=t,g=ev.g[membership],component=x['component'][t],y=ev.y[membership],
             scores=estimate,near=near,support=d.support[j])

def summarize(name,x,shared,out):
    sections=dict(observed=np.ones(len(x.q),bool),common=np.isin(x.t,shared),distant=x.near<.3,
               middle=(x.near>=.3)&(x.near<.5),close=x.near>=.5)
    c.eq(sum(sections[k].astype('i4')for k in ('distant','middle','close')),np.ones(len(x.q),'i4'))
    for sector,take in sections.items():
        z=NS(**{k:v[take]for k,v in vars(x).items()})
        header=dict(population=name,sector=sector)
        m=z.y>0
        out['coverage'].append(dict(**header,observed=len(z.q),queries=len(np.unique(z.q)),
                targets=len(np.unique(z.t)),groups=len(np.unique(z.g)),components=len(np.unique(z.component)),
                positive=int(m.sum()),weak=int((~m).sum()),median=float(np.median(z.near))if len(z.q)else None,
                support=float(np.median(z.support))if len(z.q)else None))
        tests.dichotomy(z,header,out);tests.quad(z,header,out)
        if sector=='observed':
            c.log('MEASURED',name,len(z.q),[(r['task'],r['units'],round(r.get('genuine',0),5),
                                   round(r.get('matched',0),5))for r in out['preference'][-3:]])
            c.log('OPPOSITE',name,[(r['task'],r['units'],round(r.get('genuine',0),5),
                                   round(r.get('matched',0),5))for r in out['quartets'][-2:]])

def grade(stamp):
    if (OUT/'assessment.json').exists():raise FileExistsError('assessment')
    check=tests.fixture();met.fixture()
    h,x=data(stamp)
    b=bench.bank()
    ev=met.events(b,dict(q=x['q'],target=x['eligible']))
    c.eq([(ev.y>0).sum(),(ev.y<0).sum()],[18125,13099])
    uid=np.searchsorted(x['q'],ev.q);c.eq(x['q'][uid],ev.q)
    engine=source.Engine(c.THREADS)
    chem=source.molecules(NS(s=dict(q=x['q'],target=x['eligible'])))
    shared=np.arange(c.S);snapshots={}
    for pop in api.POPULATIONS:shared=np.intersect1d(shared,x[pop+'_protein'])
    out={k:[]for k in ('coverage','preference','quartets','replicates','movement')}
    total=None
    for pop in api.POPULATIONS:
        m=confirm(chem,uid,x,ev,pop,engine)
        snapshots[pop]=c.store(OUT/(pop+'.npz'),vars(m))
        code=m.q.astype('i8')*c.S+m.t
        common=code[np.isin(m.t,shared)]
        if total is None:total=common
        c.eq(total,common)
        summarize(pop,m,shared,out)
        for j in range(DRAWS+2):
            item=h['scores'][pop+str(j)]
            out['movement'].append(dict(population=pop,replica=j,**item))
    columns={}
    for name,rows in out.items():
        path=OUT/(name+'.tsv')
        digest=bench.table(path,rows)
        with c.pin(path,digest).open('r',encoding='utf8',newline='')as f:
            if sum(1 for _ in csv.DictReader(f,delimiter='\t'))!=len(rows):raise ArithmeticError('truncated')
        columns[name]=digest
    lock=c.save(OUT/'assessment.json',dict(source=c.code(FILES),commitment=stamp,labels=bench.MAIN,
          controls=DRAWS,fixture=check,readout=columns,observed=snapshots,targets=len(shared),
          intersection=len(total),events=len(ev.q),active=int((ev.y>0).sum()),weak=int((ev.y<0).sum())))
    c.log('INTERACTION CONTROLS ASSESSED',lock)
if __name__=='__main__':
    with c.threadpool_limits(limits=1):grade(sys.argv[1])
