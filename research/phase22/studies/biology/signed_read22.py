"""Grade delayed outcomes after checking every transmitter in the signal screen."""
from pathlib import Path
import os,sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import signed_join22 as s
from signed_join22 import OUT,LAYOUTS,THREADS,sha,note,signed,log,key,graph,PLAN,PROFILES,INDICES,KEYS
from join_read22 import read,METRIC
from assessment22 import write,observations
from io22 import load
def passport(series):
    bank={}
    expected={key(i,g,b,a)for i in INDICES for g,pairs in s.programme(i)for b,a in pairs}
    expected.update(key(i,'ind',u,u)for i in INDICES for u in PROFILES)
    receipts={i:s.source(i)['receipt']for i in INDICES}
    for k in range(4):
        inputs={}
        for i in INDICES:
            r=OUT/f'bS{i:02d}'/'verified.json'
            d=signed(r,sha(r));assert not d['labels']
            inputs[KEYS[i]]=dict(forecast=sha(r),fold=d['roles'][str(k)],molecule=receipts[i])
        for layout in LAYOUTS:
            f=OUT/series/str(k)/(layout+'.json')
            stamp=sha(f);z=signed(f,stamp)
            assert z['scope']==layout and z['role']==k and z['contacts']==s.PINS[k]
            assert z['verified_previous']==s.PREVIOUS and z['plan']==sha(PLAN)and z['worker']==sha(s.__file__)
            assert not z['labels']and z['molecular']==inputs and z['orders']==sha(f.with_suffix('.npz'))
            assert set(z['policies'])==expected
            bank[f'{layout}_{k}']=stamp
    return bank
def comparisons():
    for i in [0,*s.CONTROL]:
        g=graph(i)
        direct=key(0,'chem','active','active')
        base=key(i,g,'active','active')
        for u in PROFILES:
            name=key(i,g,u,u)
            yield i,u,'exchange',name,key(i,'ind',u,u)
            if i in s.CONTROL:
                j=s.CONTROL[i]
                yield i,u,'matched',name,key(0,'chem',u,u)
                yield i,u,'position',name,key(j,graph(j),u,u)
                if u!='active':yield i,u,'overall',name,direct
            if u!='active':yield i,u,'cost',name,base
            if i not in (0,7,36):continue
            yield i,u,'loss',key(i,g+'_safe',u,u),name
            if u in ('active','logit'):
                yield i,u,'veto',key(i,g,'veto',u),key(i,g,'active',u)
            if u in ('logit','exposure_0.32'):
                yield i,u,'sender',key(i,g,'active',u),base
                yield i,u,'recipient',key(i,g,u,'active'),base
def run(unit,series):
    dest=OUT/unit;dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'verified.json').exists()
    bank=passport(series)
    issued=note(dest/'issued.json',dict(inputs=bank,previous=s.PREVIOUS,code=sha(__file__),plan=sha(PLAN),labels=False))
    log('READY',issued)
    values=[];paired=[];roles=[];special=[];panels=[]
    pool=ThreadPoolExecutor(max_workers=min(10,THREADS))
    for layout in LAYOUTS:
        data,q,axis,fold,pan=read(series,bank,layout);panels.extend(pan)
        if layout==LAYOUTS[0]:
            obs,v,_,_=observations(q,axis)
            from carrier_eval20 import interval,LATER
            p=v.population(obs,np.arange(len(q)),axis)
            distant=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['distant'])['distant'][q].astype(bool)
            ok=p.n>0;both=ok&(p.w>0)
            assert (len(q),ok.sum(),both.sum())==(18323,14631,6119)
            allrows=np.ones(len(q),bool)
            masks={'ap':ok,'recall':ok,'pref':both}
            fixed={name:y for name,y in data.items() if '__ind__' in name}
            assert len(fixed)==len(INDICES)*len(PROFILES)
        for name,rows in fixed.items():np.testing.assert_array_equal(data[name],rows)
        np.testing.assert_array_equal(fold,p.fold)
        scores=dict(zip(data,pool.map(lambda y:v.measures(p,y),data.values())))
        for name,x in scores.items():
            info=name.split('__')
            z=dict(layout=layout,method=name,molecule=info[0],contact=info[1],receiver=info[2],sender=info[3],
                   n=len(q),positive=int(ok.sum()),mixed=int(both.sum()))
            for metric in METRIC:
                z[metric]=float(x[metric][masks[metric]].mean())if metric in masks else int(x[metric].sum())
            values.append(z)
        def grade(item):
            i,u,kind,a,b=item
            outcomes=[];units=[];strata=[]
            for metric in METRIC:
                mask=masks.get(metric,allrows)
                delta=scores[a][metric].astype('d')-scores[b][metric]
                fields=dict(layout=layout,molecule=KEYS[i],policy=u,test=kind,method=a,reference=b,metric=metric)
                sel=delta[mask]
                outcomes.append(dict(**fields,n=len(sel),net=float(sel.sum()),up=int((sel>1.e-10).sum()),
                           down=int((sel< -1.e-10).sum()),**interval(sel,p.g[mask])))
                if metric not in ('ap','a10','w10','pref'):continue
                for j in range(4):
                    m=mask&(fold==j)
                    units.append(dict(**fields,role=j,n=int(m.sum()),net=float(delta[m].sum()),mean=float(delta[m].mean())))
                if kind not in ('overall','matched','position') or i not in (7,36):continue
                for desc,flag in [('distant',distant),('multiple',p.n>1),('mixed',both),('weak_only',(~ok)&(p.w>0))]:
                    m=mask&flag
                    if m.any():strata.append(dict(**fields,subset=desc,n=int(m.sum()),net=float(delta[m].sum()),
                                                     **interval(delta[m],p.g[m])))
            return outcomes,units,strata
        for a,b,c in pool.map(grade,comparisons()):paired.extend(a);roles.extend(b);special.extend(c)
        log('LAYOUT',layout,len(scores),len(paired))
    pool.shutdown()
    tables={a:write(dest,a,r)for a,r in dict(summary=values,allocation=panels,contrasts=paired,roles=roles,subgroups=special).items()}
    pin=note(dest/'verified.json',dict(code=sha(__file__),worker=sha(s.__file__),issued=issued,labels_in_issuance=False,
        tables=tables,plan=sha(PLAN),base=s.PREVIOUS,panels=len(panels),policies=len(scores),job=os.environ['PBS_JOBID']))
    log('SEALED',pin)
if __name__=='__main__':run(*sys.argv[1:])
