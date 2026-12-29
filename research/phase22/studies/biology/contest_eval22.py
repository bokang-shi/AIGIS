"""Evaluate sealed multi-view forecasts on the later development bank."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,numpy as np
import contest_send22 as s
from contest_send22 import (BASE,THREADS,PROFILES,LAYOUTS,CONTACT,METHODS,STUDY,EARLIER,REFERENCE,
                           tag,sha,note,signed,log,jobs,load)
from join_read22 import read,METRIC
from assessment22 import write,observations
PAIRS=[('multiview','direct'),('multiview','matched'),('multiview','functional'),('multiview','annotation'),
       ('multiview','focus'),('focus','direct'),('focus','placebo'),('assay','direct'),
       ('combined','direct'),('combined','multiview'),('combined','moveprotein'),
       ('combined','movepanel'),('combined','moved')]
def checks(unit,series,seed):
    bank={}
    expected={tag(key,g,a,b) for key in METHODS for g,a,b in s.policies(key)}
    expected.update(tag('prior','saved',label)for label in REFERENCE)
    for k in range(4):
        proof={key:jobs(series,key,k,seed)[1]for key in METHODS}
        for layout in LAYOUTS:
            path=BASE/unit/str(k)/(layout+'.json')
            a=sha(path);d=signed(path,a)
            assert d['scope']==layout and d['role']==k and d['contacts']==CONTACT[k]and d['earlier']==EARLIER
            assert not d['labels'] and d['proof']==proof and d['worker']==sha(s.__file__)and d['plan']==sha(STUDY)
            assert d['orders']==sha(path.with_suffix('.npz'))
            assert set(d['policies'])==expected
            bank[f'{layout}_{k}']=a
    return bank
def comparisons():
    for high,low in PAIRS:
        for g in ('ind','chem'):
            for u in PROFILES:
                yield high,u,'assignment',tag(high,g,u),tag(low,g,u)
    for i in ('direct','functional','multiview','combined','matched'):
        for u in PROFILES:
            yield i,u,'peer',tag(i,'chem',u),tag(i,'ind',u)
            if s.extra(i):
                yield i,u,'contact',tag(i,s.extra(i),u),tag(i,'chem',u)
            if u!='active':
                for g in ('ind','chem'):
                    yield i,u,'objective',tag(i,g,u),tag(i,g,'active')
        for g,a,b in s.policies(i):
            if g!='ind' and g!='chem' and not s.extra(i):continue
            if g=='ind':
                yield i,a,'previous',tag(i,g,a),tag('prior','saved','oldsingle')
            else:
                yield i,a,'previous',tag(i,g,a,b),tag('prior','saved','function')
                yield i,a,'previousbest',tag(i,g,a,b),tag('prior','saved','strong')
def run(unit,series,source,seed):
    dest=BASE/unit;dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'verified.json').exists()
    pins=checks(series,source,seed)
    issued=note(dest/'issued.json',dict(inputs=pins,previous=EARLIER,code=sha(__file__),plan=sha(STUDY),labels=False))
    values=[];paired=[];roles=[];special=[];panels=[]
    pool=ThreadPoolExecutor(max_workers=min(9,THREADS))
    for layout in LAYOUTS:
        data,q,axis,fold,pan=read(series,pins,layout);panels.extend(pan)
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
            assert len(fixed)==len(METHODS)*len(PROFILES)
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
            primary=i in ('multiview','combined')and u in ('contest','blend','screen')and kind in ('assignment','objective','previous')
            for metric in METRIC:
                mask=masks.get(metric,allrows)
                delta=scores[a][metric].astype('d')-scores[b][metric]
                fields=dict(layout=layout,molecule=i,policy=u,test=kind,method=a,reference=b,metric=metric)
                sel=delta[mask]
                outcomes.append(dict(**fields,n=len(sel),net=float(sel.sum()),up=int((sel>1.e-10).sum()),
                           down=int((sel< -1.e-10).sum()),**interval(sel,p.g[mask])))
                if not primary or metric not in ('ap','a10','w10','pref'):continue
                for j in range(4):
                    m=mask&(fold==j)
                    units.append(dict(**fields,role=j,n=int(m.sum()),net=float(delta[m].sum()),mean=float(delta[m].mean())))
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
        tables=tables,plan=sha(STUDY),base=EARLIER,panels=len(panels),policies=len(scores),job=os.environ['PBS_JOBID']))
    log('SEALED',pin)
if __name__=='__main__':run(*sys.argv[1:4],int(sys.argv[4]))
