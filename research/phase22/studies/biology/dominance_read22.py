"""Grade complete-catalogue tradeoffs and limited dominance-based admission."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,os,time
import numpy as np
from signal_read22 import ANCHORS,METRICS
from signal_issue22 import anchors,BASE,KEYS,SCHEDULE,sha,save,signed,note,load,log,THREADS,N,FRONTIER,BALANCED
from assessment22 import observations,write
from dominance22 import PLAN,METHODS
def run(unit,label):
    src=BASE/unit;dst=BASE/label
    dst.mkdir(parents=True,exist_ok=True)
    assert not (dst/'verified.json').exists()
    pin=sha(src/'issued.json');rec=signed(src/'issued.json',pin)
    assert not rec['labels'] and rec['plan']==sha(PLAN)and rec['code']==sha(Path(__file__).with_name('dominance22.py'))
    assert rec['controls']==[BALANCED,FRONTIER]
    heads,q,axis,fold=anchors();catalogue={};adaptive={}
    for method in METHODS:
        proof=rec['series'][method]
        z=load(src/(method+'.npz'),proof['packet'])
        assert list(z)==proof['methods']
        for k,x in z.items():
            if '__'in k:
                tag,policy=k.split('__');adaptive[tag,method,policy]=x
            else:catalogue[method,k]=x
    for method in ('direct','full','biology'):
        folder=BASE/'bForecastA'
        a=folder/(method+'.json')
        check=signed(a,sha(a))
        assert not check['labels'] and check['plan']==sha(SCHEDULE)
        d=load(a.with_suffix('.npz'),check['packet'],['active','conditional_floor','odds','selective','q'])
        np.testing.assert_array_equal(d.pop('q'),q)
        for k,x in d.items():catalogue[method,k]=x
    doc=note(dst/'issued.json',dict(original=pin,controls=[BALANCED,FRONTIER],reference=ANCHORS,labels=False,
        earlier={m:sha(BASE/'bForecastA'/(m+'.json'))for m in ('direct','full','biology')},
        code=sha(__file__),plan=sha(PLAN),estimates=len(catalogue)+len(adaptive)))
    obs,s,_,base=observations(q,axis)
    from carrier_eval20 import interval
    p=s.population(obs,np.arange(len(q)),axis)
    np.testing.assert_array_equal(fold,p.fold);assert p.n.size==N
    everyone=np.ones(len(q),bool);positive=p.n>0;both=positive&(p.w>0)
    assert positive.sum()==14631 and both.sum()==6119
    masks=dict(ap=positive,recall=positive,pref=both)
    pool=ThreadPoolExecutor(max_workers=min(THREADS,12))
    def measure(data):
        return dict(zip(data,pool.map(lambda x:s.measures(p,x),data.values())))
    raw=measure(catalogue);new=measure(adaptive);prior=measure(heads)
    values=[];stats=[];roles=[]
    def contrast(task):
        scope,method,policy,a,b,hold,other,name=task
        main=dict(scope=scope,method=method,policy=policy)
        d=dict(**main,reference=name)
        rows=[];by=[]
        m=dict(**main,changed=int((hold!=other).any(1).sum()),leader=int((hold[:,0]!=other[:,0]).sum()),
               swaps=int((np.sort(hold,1)!=np.sort(other,1)).any(1).sum()))
        for j,k in enumerate(METRICS):
            use=masks.get(k,everyone);x=a[k].astype('d')
            diff=x-b[k]
            if scope=='later':
                m[k]=float(x[use].mean())if k in masks else int(x.sum())
            else:
                extra=x-prior[scope+'__original'][k]
                total={'ap':18164,'pref':6481,'recall':18164}.get(k,1)
                m[k]=float(ANCHORS[scope][j]+extra[use].sum()/total)
            data=diff[use];g=p.g[use]
            rows.append(dict(**d,metric=k,n=len(data),net=float(data.sum()),more=int((data>1.e-10).sum()),
                             less=int((data< -1.e-10).sum()),**interval(data,g)))
            if k in ('ap','a10','w10','pref'):
                for u in range(4):
                    ix=use&(p.fold==u)
                    by.append(dict(**d,metric=k,role=u,n=int(ix.sum()),net=float(diff[ix].sum())))
        return m,rows,by
    tasks=[]
    for (tag,method,policy),y in new.items():
        name=tag+'__latest'
        tasks.append((tag,method,policy,y,prior[name],adaptive[tag,method,policy],heads[name],name))
    for (method,policy),y in raw.items():
        refs=[('direct','active'),('full','active')]
        if (method,policy)==('direct','active'):refs.reverse()
        if method in ('extended','bio','combined'):refs.append(('chem',policy))
        if method=='combined':refs.append(('moved',policy))
        for ref in refs:
            if ref!=(method,policy):
                tasks.append(('later',method,policy,y,raw[ref],catalogue[method,policy],catalogue[ref],'_'.join(ref)))
    seen=set()
    for row,vote,sub in pool.map(contrast,tasks):
        key=tuple(row[k]for k in ('scope','method','policy'))
        if key not in seen:
            row['changes_against']=vote[0]['reference'];values.append(row);seen.add(key)
        stats.extend(vote);roles.extend(sub)
    pool.shutdown()
    tables={k:write(dst,k,v)for k,v in dict(summary=values,effects=stats,roles=roles).items()}
    for mode in ('later','ind','joint'):
        hi=max((z for z in values if z['scope']==mode),key=lambda z:z['ap'])
        log('HIGH',mode,hi)
    log('SEALED',note(dst/'verified.json',dict(code=sha(__file__),mode='development',plan=sha(PLAN),
          tables=tables,issued=doc,labels_received_during_training=False,job=os.environ['PBS_JOBID'])))
if __name__=='__main__':run(*sys.argv[1:])
