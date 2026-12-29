"""Read and compare sealed native predictions on the existing two development clocks.

The calibration phase assembles candidate rankings from forecasts with no
outcome inputs. Only then are the frozen Phase XX population and comparison
routines imported. No reserved screen is named or available to this analysis.
"""
from pathlib import Path
import sys,os,time,json,csv
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
from scipy.special import expit
from io22 import OUT,MODEL,THREADS,sha,save,note,log,load,signed,provenance

FRAME='519f4b84fdf8c6a71abb5ead49cd4666dcdc3f136ef8b68e2237621a90280149'
SCOPE='07a961e9964d9584f6614d82eaa5cddd7720d4c49c38e0828d39b0dfc78728d1'
GUARD='27331c99b87ba94c4eb9429d1f2468c582a3accf3a83046076e35db3fc54bc9c'
ORIGINAL='nDualIssue/0fc05e2e67295671/frozen'
BASE=Path(os.environ['XX'])

def mount():
    root=BASE/'releases'/SCOPE[:16]
    assert sha(root/'SHA256SUMS')==SCOPE
    for line in (root/'SHA256SUMS').read_text().splitlines():
        pin,file=line.split('  ',1);assert sha(root/file)==pin
    sys.path.insert(0,str(root/'native'))
    os.environ['SCR']=os.environ['XX_SCR']
    import chemical_results20 as control
    return control
def observations(q,axis):
    c=mount()
    fio=c.io
    stage,bq,fold,targets,methods,candidates=c.receipt(ORIGINAL,GUARD)
    for a,b in [(q,bq),(axis,targets)]:np.testing.assert_array_equal(a,b)
    e=c.old.import_prior()
    original,keys,group,early=e.roster(fio.HOME,c.old.EARLY,c.old.EARLY_SIGN)
    raw,score,base,later,check,ref=e.previous.forecasts(fio.ROOT,e.LATE,e.LATE_DIGEST)
    n=len(q)
    for a,b in ((q,raw['q'][:n]),(fold,raw['fold'][:n]),(keys,raw['q'][n:]),
        (group,raw['fold'][n:]),(axis,original),(methods['protein'],later['protein'])):
        np.testing.assert_array_equal(a,b)
    return raw,score,early['protein'],methods['assigned']

def getrun(tag,k):
    meta=OUT/tag/f'{k}.json';r=json.loads(meta.read_text())
    assert r['k']==k and r['pin']==FRAME and r['issued'] in range(4580,4584)
    file=OUT/tag/f'{k}.npz'
    data=load(file,r['packet']);assert 'y' not in data
    assert r['labels_opened']==False
    return data,r,sha(meta)

def programs(dataset,r,label):
    z=dataset['base']
    def array(x):
        assert np.isfinite(x).all() and x.shape==z.shape
        return x
    if r.get('kind')=='utility':
        for key,x in dataset.items():
            if key in ('base','ids','axis','q'):continue
            yield key,array(x)
    elif r.get('kind')=='factor':
        for suffix in ['.100','.165','']:
            def tag(k):return dataset[k+suffix]
            prob={key:expit(tag(key))for key in ['seen','active','weak','conditional','fraction','diluted']}
            overall=prob['seen']*prob['conditional']
            credit=prob['fraction']*prob['conditional']
            def logit(a):
                a=np.clip(a,1.e-8,.9999999)
                return np.log(a)-np.log1p(-a)
            yield 'reported'+suffix,array(tag('seen'))
            yield 'binary'+suffix,array(tag('active'))
            yield 'conditionalProduct'+suffix,array(logit(overall))
            yield 'twoHead'+suffix,array(logit(credit))
            yield 'diluted'+suffix,array(tag('diluted'))
            yield 'combined'+suffix,array(logit((overall+credit+prob['active'])/3))
            for penalty in [.14,.45,1.3]:
                yield f'penalty{penalty}'+suffix,array(z-penalty*prob['weak'])
                yield f'sign{penalty}'+suffix,array(z+penalty*np.log(prob['conditional'].clip(1.e-5)))
                yield f'jointRisk{penalty}'+suffix,array(.65*z+.35*logit(credit)-penalty*prob['weak'])
    else:
        for ep,pred in dataset.items():
            if not ep.startswith('ep'):continue
            prefix=label+'_'+ep+'_'
            a,rate,cover,sign,rare=pred.transpose(2,0,1)
            yield prefix+'ap',array(a)
            yield prefix+'active',array(rate)
            yield prefix+'list',array(rare)
            yield prefix+'combo',array(.5*a+.25*rate+.25*rare)
            m=expit(cover)*expit(sign)
            yield prefix+'product',array(np.log(m.clip(1.e-10))-np.log1p(-m.clip(max=.999999)))
            yield prefix+'select',array(a+.25*np.log(expit(sign).clip(1.e-5)))

def issue(tags,dest):
    record=[];blocks=[]
    for k in range(4):
        grades={};first=None
        for label in tags:
            d,r,pin=getrun(label,k)
            if first is None:first={key:d[key]for key in ('q','axis','ids','base')}
            else:
                for name,v in first.items():np.testing.assert_array_equal(v,d[name])
            record.append(dict(source=label,k=k,receipt=pin,packet=r['packet'],issued=len(first['q'])))
            for name,value in programs(d,r,label):
                assert name not in grades
                grades[name]=value
            del d
        axis=first['axis'];ids=axis[first['ids']]
        def vote(pair):
            key,v=pair
            ret={}
            def choose(m):
                a=np.argsort(-m,1,kind='stable')[:,:10]
                return np.take_along_axis(ids,a,axis=1).astype('i2')
            ret[key]=choose(v)
            if key!='baseline' and not key.startswith(('penalty','sign','jointRisk','reported')):
                for b in [.25,.55]:
                    ret[key+f'_mix{int(b*100)}']=choose((1-b)*first['base']+b*v)
            return ret
        orders={};grades['baseline']=first['base']
        with ThreadPoolExecutor(max_workers=min(THREADS,24)) as pool:
            for out in pool.map(vote,grades.items()):orders.update(out)
        blocks.append({**orders,'q':first['q']})
        log('COMPUTED',k,len(orders))
        del grades
    q=np.concatenate([z['q']for z in blocks])
    index=q.argsort()
    assert all(set(m)==set(blocks[0])for m in blocks)
    full={n:np.concatenate([z[n] for z in blocks])[index]for n in blocks[0]}
    np.testing.assert_array_equal(full['q'],np.delete(np.arange(18324),15874))
    p=save(dest/'orders.npz',axis=axis,**full)
    stamp=note(dest/'issued.json',dict(inputs=record,packet=p,labels=False,groups=len(blocks),tags=tags,
                                       programs=len(full)-1,**provenance(__file__)))
    return stamp

def write(root,name,rows):
    file=root/(name+'.tsv')
    temp=file.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='')as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    temp.replace(file)
    return sha(file)

def score(orders,obs,scorer,earlier,axis,clock,baseline='baseline',extra=(),byfold=True):
    n=18323 if clock=='late' else 21841
    pop=scorer.population(obs,np.arange(n),axis)
    ref=orders[baseline]
    if n>len(ref):ref=np.r_[ref,earlier]
    stats=scorer.measures(pop,ref)
    def row(key):
        y=orders[key] if n==18323 else np.r_[orders[key],earlier]
        z=scorer.measures(pop,y)
        summary=dict(clock=clock,method=key,**scorer.summary(pop,z,np.ones(len(y),bool)))
        detail=[];strata=[];paired=[]
        if byfold:
            for k in range(4):
                detail.append(dict(clock=clock,method=key,fold=k,**scorer.summary(pop,z,pop.fold==k)))
            for name,mask in [('single',pop.n==1),('multiple',pop.n>1),('weak_only',(pop.w>0)&(pop.n==0)),
                ('both',(pop.n>0)&(pop.w>0)),('no_weak',(pop.w==0)&(pop.n>0))]:
                strata.append(dict(clock=clock,method=key,subset=name,**scorer.summary(pop,z,mask)))
        for refname in [baseline,*extra]:
            if key==refname:continue
            prev=ref if refname==baseline else (orders[refname] if n==18323 else np.r_[orders[refname],earlier])
            b=stats if refname==baseline else scorer.measures(pop,prev)
            delta=scorer.compare(pop,y,prev,z,b)
            trans=delta['old_new_weak_unmeasured_active']
            for k,r in delta['paired'].items():
                paired.append(dict(clock=clock,method=key,reference=refname,metric=k,
                  lists=delta['changed_lists'],first=delta['changed_leader'],membership=delta['changed_sets'],
                  affected_groups=delta['affected_groups'],weak_to_active=trans[0][2],active_to_weak=trans[2][0],
                  unknown_to_active=trans[1][2],active_to_unknown=trans[2][1],**r))
        return summary,detail,strata,paired
    results=[[],[],[],[]]
    with ThreadPoolExecutor(max_workers=min(THREADS,24))as pool:
        for s,d,t,p in pool.map(row,orders):
            results[0].append(s);results[1].extend(d);results[2].extend(t);results[3].extend(p)
    if baseline=='baseline':
        val=next(v for v in results[0] if v['method']==baseline)
        assert abs(val['map10']-(.6719511444110143 if n==18323 else .6782264216542063))<1.e-10
    return results

def main(name,tags):
    dest=OUT/name;dest.mkdir(exist_ok=True,parents=True)
    stamp=issue(tags,dest)
    rec=signed(dest/'issued.json',stamp);log('SEALED',stamp)
    predictions=load(dest/'orders.npz',rec['packet'])
    axis=predictions.pop('axis');q=predictions.pop('q')
    # Only now load any label-bearing population.
    obs,scorer,earlier,control=observations(q,axis)
    np.testing.assert_array_equal(predictions['baseline'],control)
    tables={k:[]for k in ['metrics','folds','subsets','paired']}
    for clock in ['late','pooled']:
        values=score(predictions,obs,scorer,earlier,axis,clock)
        for tab,rows in zip(tables,values):tables[tab]+=rows
        for r in sorted(values[0],key=lambda r:-r['map10'])[:5]:
            log(clock,r['method'],round(r['map10'],7),r['active1'],r['active10'],r['weak10'])
    rec={key:write(dest,key,rows)for key,rows in tables.items()}
    log('VERIFIED',note(dest/'summary.json',dict(issued=stamp,tables=rec,guard=GUARD,read=SCOPE,**provenance(__file__))))
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
