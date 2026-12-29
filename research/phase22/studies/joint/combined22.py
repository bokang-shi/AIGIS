"""Cross a response-aware molecular field with agreement-trained Joint transport.

No training outcomes, archived reference decisions, or suppressed labels
are inputs to the policies. Compare two fixed reference lists after issue.
"""
from pathlib import Path
import json,os,sys,time,gc
import numpy as np
import crossed22 as c
import response22 as response
from assessment22 import getrun
from io22 import OUT,save,note,sha,signed,load,log,provenance
JOINT='3a97537ae2fb9b3d1ba800f0457fe0e5ce4368e6b15396dc73cd210513a68173'
TREES='a06340564e0eb47e4cd0378170fb9fd67b7ff0d287d41eec3db30a5af2153264'

def contacts(k,mode):
    prior=signed(c.BASE/'jReadB/summary.json',JOINT)
    root=c.BASE/'jCrossB'
    tag=f'{k}_{mode}'
    stamp=prior['omissions'][mode][k]
    issue=signed(root/(tag+'.json'),stamp)
    assert not issue['labels']and not any(issue['control_differences'].values())
    p=root/'contacts'/tag
    v=signed(p.with_suffix('.json'),issue['weights'])
    assert v['role']==k and not v['labels']
    packets=load(p.with_suffix('.npz'),v['packet'])
    train=signed(OUT/'nReadTree/issued.json',TREES)
    assert not train['labels']
    d,r,pin=getrun('nFactorA',k)
    record,=[v for v in train['inputs']if v['source']=='nFactorA'and v['k']==k]
    assert pin==record['receipt']and r['packet']==record['packet']
    np.testing.assert_array_equal(d['q'],packets['q'])
    return packets,d,root/(tag+'.npz'),issue

def rows(slot,name):
    k=(slot-1)%4;mode=c.LAYOUTS[(slot-1)//4]
    start=time.monotonic()
    dest=c.BASE/name
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/f'{k}_{mode}.npz'
    d,p,backup,ref=contacts(k,mode)
    t=c.transport()
    axis=p['axis'];ids=p['ids'];z=p['base']
    assert ids.shape==z.shape==(len(p['q']),112) and len(axis)==2117
    scores=response.individual(z,p)
    signal=scores.pop('signal')
    for tag in ['.100','']:
        variant=response.individual(z,p,tag)
        scores['fusion'+(tag or '.270')]=variant['fusion']
    direct={};masses={};orders={}
    for key,score in scores.items():
        dist=response.distribution(ids,score,len(axis))
        direct[key]=axis[np.take_along_axis(ids,np.argsort(-score,axis=1,kind='stable')[:,:10],axis=1)]
        orders[key]=direct[key]
        masses[key]=dist
    baseline=masses['origin']
    # Order the graph variants explicitly. No other public decision controls
    # are changed. Preserve ordinary singletons.
    for tag,front in c.graphs(t,d):
        if tag not in ('main','active','no_conflict','select','negative','signed','chem24'):continue
        path2=t.route(front,front)
        neutral=front.trust==0.
        def record(key,rank,source):
            ret=c.top(rank,axis);ret[neutral]=direct[source][neutral]
            orders[tag+'__'+key]=ret
        def send(x):return t.advance(x,front,path2)
        for label in scores:
            if tag in ('active','select','signed','chem24') and label not in ('origin','fusion','portable'):continue
            own=masses[label]
            message=send(own)
            initial=t.mix(own,front.trust,message)
            record(label,initial,label)
            if label=='origin':plain=message.copy()
            if tag in ('main','negative','no_conflict') and label in ('origin','fusion','portable','conditional'):
                for w in (.27,.75):
                    record(label+'_sign'+str(w),response.target_penalty(initial,ids,signal,w),label)
                cautious=response.conservative(front.trust,own,message)
                record(label+'_overlap',t.mix(own,cautious,message),label)
                if label!='origin':
                    record(label+'_receiver',t.mix(own,front.trust,plain),label)
                    record(label+'_speaker',t.mix(baseline,front.trust,message),'origin')
                record(label+'_near',t.mix(own,front.trust,front.op@own),label)
        del path2
    assert all(np.isin(a,axis).all() and (np.diff(np.sort(a,axis=1),1)>0).all()for a in orders.values())
    packet=save(path,q=d['q'],axis=axis,**orders)
    # Exact control replay after all forecasts leave the prediction routine.
    lookup={'origin':'retained','main__origin':'retained__main__retained',
            'negative__origin':'retained__negative__retained','no_conflict__origin':'retained__no_conflict__retained'}
    control=load(backup,ref['packet'],list(lookup.values()))
    diff={key:int((orders[key]!=control[tag]).sum())for key,tag in lookup.items()}
    confirmed=note(path.with_suffix('.json'),dict(**provenance(__file__),molecular=TREES,contacts=JOINT,role=k,
        layout=mode,members=len(d['q']),labels=False,packet=packet,checks=diff,policies=len(orders),
        seconds=time.monotonic()-start))
    log('SIGNED',mode,k,confirmed,diff)
    assert not any(diff.values())

if __name__=='__main__':rows(int(os.environ['SLOT']),sys.argv[1])
