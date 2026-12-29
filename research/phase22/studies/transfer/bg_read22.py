"""Price familiarity-corrected discoveries with fixed prior exposure only."""
import json,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from risk22 import ROOT,sha,receipt,read,HISTORY,log,THREADS,save
from combination22 import KNOWN,fuse,base_orders
from price_read22 import MODES
from compare22 import historical,outcomes,EVENT,SET,details,diff,write,pin
from background22 import LABELS,ISSUE
PRE='cef0f2126b13b8cb682ab7bfc05a47956f6f0b0f600d512d2378f714daac8c15'
COHORTS={
 'history':['complete','conditional','coverage','frequency','native','partial'],
 'modalities':['early','sequence','regional'],
 'rare':['conditional','partial','native'],
 'duet':['coverage','conditional'],
 'global':['coverage','complete','native'],
 'presence':['frequency','coverage','partial'],
 'reference':['static','rewired']}
def packet(folder,h,mode):
    path=ROOT/folder/mode
    done=path/'issued.json'
    card=json.loads(done.read_bytes())
    cfg=card['cfg']
    assert cfg['code']==PRE and cfg['history']==HISTORY and cfg['source']==ISSUE
    assert not card['used_later_outcomes'] and cfg['policy']==mode
    assert cfg['recipes']==LABELS
    meta=pin(path/'prior.json',card['calibrators'])
    assert meta['cfg']==cfg
    votes=[];cost=[]
    for y,d in enumerate(h.dated,2021):
        c=pin(path/(str(y)+'.json'),card['years'][str(y)])
        assert c['cfg']==cfg and c['year']==y and c['prior']==card['calibrators']
        a=read(path/(str(y)+'.npz'),c['forecasts'])
        np.testing.assert_array_equal(a.row,d['row'])
        assert np.isin(a.order,d['risk']).all() and np.isfinite(a.price).all()
        assert (np.diff(np.sort(a.order,axis=2),axis=2)>0).all()
        assert a.labels.tolist()==LABELS and a.order.shape==(len(a.row),len(LABELS),32)
        votes.append(a.order);cost.append(a.price)
    return mode,(np.concatenate(votes),np.concatenate(cost),sha(done))

def run(source,end):
    t=time.monotonic()
    dest=ROOT/end
    dest.mkdir(exist_ok=True,parents=True)
    h=historical()
    prior,near,cut=base_orders(h)
    with ThreadPoolExecutor(max_workers=6)as pool:
        orders=dict(pool.map(lambda k:packet(source,h,k),MODES))
    ctrl=prior['pseudo']
    stamp={k:x[2]for k,x in orders.items()}
    # Predetermined fusions before joining 2021–2023 outcomes. Preserve
    # selected 32-entry lists for each ensemble in the private study bank.
    def combine(key):
        name,recipe=key
        labels=COHORTS[name]
        idx=LABELS.index(recipe)
        arr=[orders[n][0][:,idx,:]for n in labels]
        base=fuse(arr,[1./len(arr)]*len(arr),8.)
        spec={'raw':base}
        for mix,prior_weight in [('half',.50),('guarded',.69),('wide',.32)]:
            spec[mix]=fuse([ctrl,base],[prior_weight,1.-prior_weight],6.)
        path=dest/'lists'/(name+'_'+recipe+'.npz')
        check=save(path,True,**spec)
        return name,recipe,spec,check
    registry={}
    for j,v in orders.items():
        for k,key in enumerate(LABELS):
            registry[j,key,'individual']=(v[0][:,k,:],v[1][:,k,:])
    blends=[(name,k)for name in COHORTS for k in ['consensus','rarity','normalised','specific','fit','profit']]
    seals={}
    with ThreadPoolExecutor(max_workers=min(THREADS,12))as pool:
        for name,k,fields,sig in pool.map(combine,blends):
            seals[name+'_'+k]=sig
            for mode,roster in fields.items():registry[name,k,mode]=(roster,None)
    for key in ('pseudo','combined','annotation','native','sequence'):
        registry['XIX',key,'prior']=(prior[key],None)
    log('PREPARED',receipt(dest/'issued.json',dict(inputs=stamp,prior=SET,known=KNOWN,calendar=HISTORY,
        blends=seals,code=sha(__file__),cohorts=COHORTS,layouts=len(registry))))
    b=outcomes(h)
    def assess(key):
        assignment,method,layout=key
        ids,price=registry[key]
        values=None if price is None else (price[:,0],price[:,1],cut[:,0],cut[:,1])
        hits=(ids[b.i]==b.tn[:,None])
        cover=np.zeros(len(b.q),bool);cover[b.new]=hits.any(1)
        ranks,competition,extra,subgroups=details(h,b,layout,method,ids,assignment,price,cover,values)
        for part in subgroups:part.pop('at128')
        return ranks,competition,subgroups,np.maximum.accumulate(hits,axis=1)[:,[0,2,9,31]]
    tables={'ranks':[],'trade':[],'groups':[],'effects':[]}
    binary={}
    with ThreadPoolExecutor(max_workers=min(THREADS,10))as pool:
        for key,(r,c,g,took)in zip(registry,pool.map(assess,registry)):
            tables['ranks'].extend(r);tables['trade'].extend(c);tables['groups'].extend(g)
            binary[key]=took
    for key,hits in binary.items():
        mode,rule,mixture=key
        if mode=='XIX':continue
        refs=[('XIX','pseudo','prior')]
        if rule!='consensus':refs.append((mode,'consensus',mixture))
        if mode=='complete':refs.extend([('rewired',rule,mixture),('static',rule,mixture)])
        if mode in COHORTS and mode!='reference':refs.append(('reference',rule,mixture))
        for ref in refs:
            control=binary[ref]
            for depth,k in enumerate([1,3,10,32]):
                for metric,sel in [('active',b.na[b.new]),('weak',b.nw[b.new])]:
                    hit=hits[sel,depth];old=control[sel,depth]
                    for group,idx in [('family',b.family[b.new]),('receptor',b.tn),('chemical',b.h[b.new])]:
                        v,lo,hi,n,omit,u,d=diff(hit.astype(float)-old,idx[sel])
                        tables['effects'].append(dict(assignment=mode,rule=rule,layout=mixture,depth=k,
                            reference='-'.join(ref),metric=metric,unit=group,total=int(sel.sum()),hits=int(hit.sum()),
                            old=int(old.sum()),additional=int((hit&~old).sum()),lost=int((old&~hit).sum()),
                            effect=v,lo=lo,hi=hi,omit=omit,groups=n,up=u,down=d))
    docs={name:write(dest/(name+'.tsv'),rows)for name,rows in tables.items()}
    log('SEALED',receipt(dest/'verified.json',dict(issued=sha(dest/'issued.json'),calendar=EVENT,inputs=stamp,
                   source=sha(__file__),tables=docs,seconds=round(time.monotonic()-t,2))))
    for depth in (1,3,10,32):
        print('TOP',depth,max([v for v in tables['ranks']if v['depth']==depth],key=lambda v:v['active']))
    print('TRADE',max(tables['trade'],key=lambda v:v['net']))
if __name__=='__main__':run(*sys.argv[1:])
