"""Verify annual target rankings, price switches, then read outcomes.

Do not supply assessment labels to the ranker or the exchange rule.
Choices are hashed first. Report nomination recall and full competition.
Hold nominations fixed when contrasting the gate against shuffled support.
"""
from pathlib import Path
import sys,time
from threadpoolctl import threadpool_limits
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from corroborate22 import ROOT,OLD,BASES,SEED,stamp,read_card,read,sha,receipt,log,historical,THREADS
from support_read22 import prices,score
from compare22 import EVENT,SET,outcomes,diff,write
from combination22 import KNOWN

CODE='4b87f06f53c54dad14db5d87445c1dc89f71df1d3c3ef1233ba09c4666c6e27c'
def verified(h,label,role):
    root=ROOT/label
    f=root/'issued.json'
    card=read_card(f)
    cfg=dict(source=CODE,parent=OLD,annual=SET,identity=stamp(h.row),action=role,arms=BASES,seed=SEED,labels=False)
    assert card['cfg']==cfg
    codes={}
    units=[]
    for y in [2021,2022,2023]:
        file=root/(str(y)+'.json')
        assert sha(file)==card['years'][str(y)]
        meta=read_card(file)
        assert meta['cfg']==cfg
        t=read(file.with_suffix('.npz'),meta['digest'])
        np.testing.assert_array_equal(h.row[h.year==y],t.row)
        assert np.isin(t.orders,h.dated[y-2021]['risk']).all()
        assert np.all(np.diff(np.sort(t.orders,axis=2),axis=2)>0)
        if units:np.testing.assert_array_equal(t.names,units[0].names)
        assert t.names.tolist()==meta['policies']
        units.append(t)
    names=units[0].names.tolist()
    orders=np.concatenate([u.orders for u in units])
    signals=np.concatenate([u.signals for u in units])
    assert orders.shape==(60751,44,32) and signals.shape==(60751,44,12)
    assert np.isfinite(signals).all() and not (orders[:,:,0,None]==h.known[:,None,:]).any()
    return names,orders,signals,sha(f)

def allocation(a,w,e):
    i=np.arange(len(a))
    high,regional,place,confirm,agreement,repeat,above,consensus,prior,lift,top,broad=e.T
    aligned=(regional>place+.08)&(confirm>.34)
    stable=(broad>.44)&(top>.1)
    precise=(regional>place+.14)&(confirm>.36)
    overlap=(consensus>.29)&(lift>.18)
    for price in ('compete','first'):
        if price=='compete':
            margin=(a[:,5:]-.2*w[:,5:])*np.sqrt(10./np.arange(6.,11.))
        else:
            margin=a[:,5:]*np.array([1.5,1.4,1.3,1.2,1.1])-.05*w[:,5:]
        pos=(9-np.argmin(margin[:,::-1],axis=1)).astype('i1')
        assert (pos>=5).all()
        cost=a[i,pos];risk=w[i,pos]
        cheap=(cost<.004)
        gates={
            'aligned':cheap&aligned,
            'narrow':(cost<.002)&aligned,
            'precise':cheap&precise,
            'sparing':(cost<.002)&precise,
            'confidence':cheap&aligned&((consensus>.33)|(lift>.35)),
            'excess':cheap&aligned&stable,
            'common':cheap&aligned&overlap,
            'independent':cheap&aligned&(agreement>.15),
            'shared':cheap&aligned&(repeat>.2),
            'rare':cheap&aligned&(above>.40),
            'broad':cheap&(aligned|(stable&(broad>.58)&(above>.2))),
            'expensive':(cost<.008)&aligned,
            'supported':cheap&(aligned|((consensus>.6)&(top>.5)&(regional>place))),
            'identity':cheap&(confirm>.34)&(regional>place-.05),
            'counter':cheap&(confirm>.34)&(regional+.08<place),
            'all':cheap,
        }
        for label,mask in gates.items():
            yield price,label,pos,mask

def execute(tag,base):
    started=time.monotonic()
    h=historical()
    dest=ROOT/tag
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'verified.json').exists()
    a,w=prices(h)
    pred={}
    labels=['actual','donor','query']
    hashes={}
    routes={}
    for j,role in enumerate(labels):
        keys,orders,signals,m=verified(h,base+str(j+1),role)
        if j:
            for v in ('joint','cluster','overlap','vote','static','rare'):
                np.testing.assert_array_equal(orders[:,keys.index(v)],pred['actual'][1][:,keys.index(v)])
        pred[role]=(keys,orders,signals)
        hashes[role]=m
        for k,key in enumerate(keys):
            routes[role+'_'+key]={s+'_'+q:stamp(np.where(g,pos,-1).astype('i1'))
                for s,q,pos,g in allocation(a,w,signals[:,k])}
    seal=receipt(dest/'choices.json',dict(code=sha(__file__),archives=hashes,target_ids=False,choices=routes,
                   known=KNOWN,labels=False,slots=list(range(6,11))))
    log('CHOICES',seal)
    b=outcomes(h)
    def run(pair):
        role,k=pair
        names,orders,signals=pred[role]
        choices=list(allocation(a,w,signals[:,k]))
        assert routes[role+'_'+names[k]]=={s+'_'+q:stamp(np.where(g,pos,-1).astype('i1'))
                for s,q,pos,g in choices}
        rows,scores=score(h,b,names[k],orders[:,k],choices)
        for x in rows:x['assignment']=role
        for row in scores:row['assignment']=role
        return rows,scores
    tables={'unfamiliar':[],'admit':[],'paired':[]}
    with ThreadPoolExecutor(max_workers=min(10,THREADS))as pool:
        for rows,scores in pool.map(run,[(role,k)for role in labels for k in range(len(keys))]):
            tables['unfamiliar'].extend(rows)
            tables['admit'].extend(scores)
    matched={}
    for role in labels:
        names,orders,_=pred[role]
        matched[role]=np.maximum.accumulate(orders[b.i]==b.tn[:,None,None],axis=2)
    for k,name in enumerate(keys):
        for ref,refname in [('actual','cluster'),('actual','joint'),('donor',name),('query',name)]:
            if ref=='actual'and refname==name:continue
            for depth in [1,10,32]:
                flag=b.active[b.new]
                left=matched['actual'][flag,k,depth-1]
                right=matched[ref][flag,keys.index(refname),depth-1]
                for axis,cluster in [('group',b.h),('family',b.family)]:
                    d,lo,hi,n,omit,u,v=diff(left.astype('d')-right,cluster[b.new][flag])
                    tables['paired'].append(dict(method=name,reference=refname,assignment=ref,depth=depth,axis=axis,
                       n=len(left),hits=int(left.sum()),base=int(right.sum()),additional=int((left&~right).sum()),
                       lost=int((~left&right).sum()),delta=d,lo=lo,hi=hi,groups=n,omit=omit,up=u,down=v))
    def one(key,slot,gate):
        x,=[r for r in tables['admit']if r['method']==key and r['assignment']=='actual'
              and r['slot']==slot and r['gate']==gate]
        return x
    target=one('cluster','compete','aligned')
    assert [target[k]for k in ('admitted','active','lost','net_weak')]==[10521,23,9,-3]
    assert abs(target['map10']-.5637014562140249)<1.e-9
    assert all(x['active']==121 for x in tables['unfamiliar'] if x['method']=='joint'and x['depth']==10)
    files={k:write(dest/(k+'.tsv'),v)for k,v in tables.items()}
    log('ENDPOINTS',receipt(dest/'verified.json',dict(source=sha(__file__),proposal=CODE,choices=seal,archives=hashes,
      tables=files,prices=KNOWN,observations=EVENT,original=dict(map10=b.base.map10,active=int(b.base.a.sum()),
      weak=int(b.base.w.sum())),seconds=time.monotonic()-started)))
    for k in [1,10]:
        print('DEPTH',k,max([x for x in tables['unfamiliar']if x['depth']==k and x['assignment']=='actual'],
            key=lambda x:x['active']))
    for k in ('net','map10'):
        print('BEST',k,max([x for x in tables['admit']if x['assignment']=='actual'],key=lambda x:x[k]))

if __name__=='__main__':
    with threadpool_limits(limits=1):execute(*sys.argv[1:])
