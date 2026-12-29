"""Equal-cost comparisons and an exchangeability diagnostic on gate selection.

Budget, positions, identities and stratification are fixed before loading
development measurements. The historical winning rule was selected on this
calendar. Its conditional randomisation rates are descriptive.
"""
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from admissible22 import (verified,prices,allocation,receipt,ROOT,OLD,KNOWN,EVENT,SET,stamp,log,THREADS,historical,
    write,sha,outcomes,score)

MODELS=['assay','cluster','joint','register_boost','overlap','diversity','monopoly']
ROLES=['actual','donor','query']
SIZES=[250,500,1000,2000,4000,7000,10000]
SEED=32623
def markings(a,w,e):
    high,regional,place,confirm,agreement,repeat,above,consensus,prior,lift,top,broad=e.T
    i=np.arange(len(a))
    key,=(x for x in allocation(a,w,e)if x[:2]==('first','precise'))
    pos,take=key[2:]
    cost=a[i,pos];risk=w[i,pos]
    relative=regional-place
    raw=np.minimum((relative-.14)*2.,confirm-.36)
    strict=np.minimum(raw,(.004-cost)*100.)
    assert np.array_equal(strict>0,take)
    choices={'threshold':strict,'support':raw,'margin':relative,'low_cost':-cost,'negative':-relative,
         'target':.65*raw+.15*top+.1*consensus+.1*lift,
         'economy':raw-60*cost+5*risk,'veto':np.minimum(relative-.14,.85*(confirm-.36))-20*cost}
    return pos,take,cost,risk,choices

def top(scores,budget,groups):
    # Select exact numbers per stratum with stable storage order as tie break.
    out=np.zeros(len(scores),bool)
    for g,m in budget.items():
        if m==0:continue
        group=np.flatnonzero(groups==g)
        assert len(group)>=m
        out[group[np.argsort(-scores[group],kind='stable')[:m]]]=True
    assert int(out.sum())==sum(budget.values())
    return out

def strata(y,t,cost,pos):
    low=np.minimum(7,np.floor(cost*2000.)).astype('i8')
    return {'same_year':y,'year_slot':y*10+pos,'year_price':y*10+low,
            'year_target':y*20429+t,'target_price':(y*20429+t)*10+low}

def seals(h,a,w,base):
    refs={}
    matrices={}
    for role,label in zip(ROLES,[1,2,3]):
        names,o,s,c=verified(h,base+str(label),role)
        refs[role]=c
        for m in MODELS:
            k=names.index(m)
            matrices[role,m]=(o[:,k].copy(),s[:,k].copy())
        del o,s
    decisions={};digests={}
    for m in MODELS:
        q=matrices['actual',m][1]
        pos,take,cost,risk,metric=markings(a,w,q)
        year=h.year.astype('i8')
        # Restrict every allocation to positions below the same price cap.
        pool=cost<.004
        assert np.all(pool[take])
        target={int(y):int(take[year==y].sum())for y in np.unique(year)}
        if m=='assay':assert sum(target.values())==7016
        for role in ROLES:
            ids,signal=matrices[role,m]
            candidate,_,_,_,weights=markings(a,w,signal)
            np.testing.assert_array_equal(candidate,pos)
            cases=[('first','reference',pos,take)]
            for n,x in weights.items():
                match=top(np.where(pool,x,-np.inf),target,year)
                assert np.all(pool[match])
                if n=='threshold'and role=='actual':np.testing.assert_array_equal(match,take)
                cases.append(('first','equal_'+n,pos,match))
                if n in ('threshold','economy','target','veto','support'):
                    order=np.argsort(-np.where(pool,x,-np.inf),kind='stable')
                    for size in SIZES:
                        assert pool.sum()>=size
                        gate=np.zeros(len(pool),bool)
                        gate[order[:size]]=True
                        cases.append(('first',n+'_'+str(size),pos,gate))
            key=role+'_'+m
            decisions[key]=(ids,cases)
            digests[key]={n:stamp(np.where(admitted,positions,-1).astype('i1'))for _,n,positions,admitted in cases}
    return decisions,digests,refs

def randomisation(h,b,model,ids,cases,a):
    i=np.arange(len(h.year));pos,gate=cases[0][2:]
    cost=a[i,pos];pool=cost<.004
    t=ids[:,0].astype('i8')
    yes=t[b.q]==b.t
    assert not np.any(yes&b.role)
    added=np.zeros(len(t),'i4')
    added[b.q[yes]]=b.active[yes].astype('i4')
    assert added.sum()==np.sum(yes&b.active)
    lost=b.base.a[i,pos].astype('i4')
    rng=np.random.default_rng(SEED)
    reps=16384
    rows=[]
    for label,group in strata(h.year.astype('i8'),t,cost,pos).items():
        agg=np.stack([np.bincount(np.unique(group[pool],return_inverse=True)[1].ravel(),weights=z[pool])
                      for z in [np.ones(len(gate)),gate,added,lost,added*lost]],axis=1).astype(np.int64)
        sim_a=np.zeros(reps,'i4');sim_d=sim_a.copy()
        expected_a=0.;expected_d=0.;frozen=0
        for n,k,u,v,both in agg:
            if k==0:continue
            if k==n:frozen+=k
            expected_a+=k*u/n;expected_d+=k*v/n
            if not (u or v):continue
            if k==n:
                sim_a+=u;sim_d+=v
                continue
            sample=rng.multivariate_hypergeometric([u-both,v-both,both,n-u-v+both],k,size=reps)
            sim_a+=sample[:,0].astype('i4')+sample[:,2].astype('i4')
            sim_d+=sample[:,1].astype('i4')+sample[:,2].astype('i4')
        obs_a=int(added[gate].sum());obs_d=int(lost[gate].sum())
        net=sim_a-sim_d
        rows.append(dict(method=model,strata=label,pool=int(pool.sum()),admitted=int(gate.sum()),frozen=frozen,
            levels=len(agg),active=obs_a,lost=obs_d,net=obs_a-obs_d,expected_active=expected_a,expected_lost=expected_d,
            expected_net=expected_a-expected_d,lo=int(np.quantile(net,.025,method='lower')),
            hi=int(np.quantile(net,.975,method='higher')),draws=reps,at_least=int(np.sum(net>=obs_a-obs_d))))
    return rows

def run(base,tag):
    dest=ROOT/tag
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'verified.json').exists()
    h=historical()
    a,w=prices(h)
    choices,digests,refs=seals(h,a,w,base)
    seal=receipt(dest/'choices.json',dict(annual=SET,known=KNOWN,reader=sha(__file__),registrations=refs,
        masks=digests,labels=False,seed=SEED))
    log('SEALED',seal)
    b=outcomes(h)
    def evaluate(pair):
        role,m=pair
        ids,cases=choices[role+'_'+m]
        _,r=score(h,b,m,ids,cases)
        return [dict(assignment=role,**x) for x in r]
    with ThreadPoolExecutor(max_workers=min(10,THREADS))as pool:
        results=[x for sub in pool.map(evaluate,[(r,m)for r in ROLES for m in MODELS]) for x in sub]
    rnd=[x for m in MODELS for x in randomisation(h,b,m,*choices['actual_'+m],a)]
    q,=[x for x in results if x['assignment']=='actual'and x['method']=='assay'and x['gate']=='equal_threshold']
    assert (q['active'],q['lost'],q['admitted'])==(23,2,7016)
    files={k:write(dest/(k+'.tsv'),rows) for k,rows in [('prices',results),('conditional',rnd)]}
    log('RESULT',receipt(dest/'verified.json',dict(tables=files,assignments=seal,registrations=refs,events=EVENT,
         code=sha(__file__),known=KNOWN,seed=SEED)))
    print('EQUAL',q,flush=True)
    print('CONDITIONAL',rnd[0],rnd[4],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(*sys.argv[1:])
