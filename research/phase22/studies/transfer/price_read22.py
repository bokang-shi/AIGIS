"""Score sealed all-receptor rankings on the historical development calendar.

These outcomes have been used in earlier development cycles. The signing
boundary is for auditability of the score generation, not a claim of unseen
test results. Only new risk-set exposures are scored for separate retrieval.
"""
import os,sys,time,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from risk22 import ROOT,THREADS,sha,receipt,read,log,HISTORY
from combination22 import NAMES,SET,KNOWN,fetch
from compare22 import historical,outcomes,details,diff,sparse_stats,write,pin,EVENT
PROGRAM='d1fa7c004515ca5351054fd998faedb6d7c5d5f43504acb6a060ab740b3dda78'
CURRENT='efc6a98c9a37c959eef12cde84c515c8bb9c709fffffcea202433912713617c3'
MODES=['complete','rewired','static','early','regional','control','sequence','conditional',
       'frequency','native','coverage','partial']

def sources(tag,files):
    units={}
    releases={}
    for name in files.split(','):
        d=ROOT/name
        p=d/'manifest.json'
        legacy=not p.is_file()
        if legacy:p=d/'complete.json'
        source=PROGRAM if legacy else CURRENT
        data=json.loads(p.read_bytes())
        assert data['calendar']==HISTORY and data['program']==source and data['previous']==SET
        releases[name]=sha(p)
        for k,s in data['modes'].items():
            header_dir=ROOT/(name+'_receipt') if legacy and k=='complete' else d
            header=pin(header_dir/(k+'.json'),s)
            assert header['name']==k and header['source']==source and header['base']==SET
            assert header['masked_history']==HISTORY and not header['used_later_labels']
            assert header['known']==KNOWN and k not in units
            assert header['input']==sha(ROOT/tag/k/'issued.json')
            assert header['digest']==sha(d/(k+'.npz'))
            units[k]=(d,header)
    assert sorted(units)==sorted(MODES)
    return units,releases

def leading(first,rest):
    # An actual 32-entry modified list for the max-utility policy. Only a
    # single lead is eligible for displacement. Retain the original order
    # of residual entries and drop the tail when the lead was not present.
    r=np.column_stack([first,rest])
    flag=r[:,1:]==first[:,None]
    ind=np.arange(1,32)[None,:]+np.cumsum(flag[:,:31],axis=1)
    lane=np.column_stack([first,np.take_along_axis(r,ind,axis=1)])
    assert (np.diff(np.sort(lane,axis=1),axis=1)>0).all()
    return lane

def study(h,b,tag,paths,mode):
    d,item=paths[mode]
    a=read(d/(mode+'.npz'),item['digest'])
    ticks=[];effects=[];strata=[];patterns={};source=[]
    def evaluate(layout,method,orders,values=None):
        assert orders.shape[0]==len(b.year) and orders.shape[1]in (32,128)
        for t,r in enumerate(h.dated,2021):
            assert np.isin(orders[h.year==t],r['risk']).all()
        assert (np.diff(np.sort(orders,axis=1),axis=1)>0).all()
        wide=orders.shape[1]==128
        covered=np.zeros(len(b.t),bool)
        covered[b.new]=(orders[b.i]==b.tn[:,None]).any(1)
        if wide:
            ticks.append(dict(layout=layout,assignment=mode,method=method,depth=128,
                weak=int((covered&b.nw).sum()),active_2021=int((covered&b.na&(b.end==2021)).sum()),
                active_2022=int((covered&b.na&(b.end==2022)).sum()),active_2023=int((covered&b.na&(b.end==2023)).sum()),
                **sparse_stats(covered,b.na,b.t,b.family)))
        prices=None if values is None else (values[:,0],values[:,1],a.cut[:,0],a.cut[:,1])
        if values is not None:assert np.isfinite(values).all() and np.isfinite(a.cut).all()
        d1,d2,unused,d4=details(h,b,layout,method,orders[:,:32],mode,values,covered,prices)
        if not wide:
            for part in d4:part['at128']=None
        ticks.extend(d1);effects.extend(d2);strata.extend(d4)
        patterns[method]={k:(orders[b.i,:k]==b.tn[:,None]).any(1)for k in [1,3,10,32]}
        if wide:patterns[method][128]=covered[b.new]
    for y,r in enumerate(h.dated,2021):
        v,s=fetch(tag,mode,y)
        assert s==item['input']
        np.testing.assert_array_equal(v.row,r['row'])
        source.append(v.ids)
    for j,key in enumerate(NAMES):
        order=np.concatenate([v[:,j,:]for v in source])
        evaluate('full',key,order,a.valid[:,j,:])
    del order,source
    evaluate('fusion','novel',a.novel)
    for k in item['fusion']:evaluate('fusion',k,getattr(a,k))
    evaluate('choice','priority',leading(a.first,a.novel),a.priority)
    log('SCORED',mode,max(t['active']for t in ticks if t['depth']==10),max(t['net']for t in effects))
    return ticks,effects,strata,patterns

def run(tag,files,dest):
    stamp=time.monotonic()
    paths,releases=sources(tag,files)
    h=historical()
    b=outcomes(h)
    positions={};ticks=[];effects=[];strata=[];comparisons=[];comp=[]
    for j,m in enumerate(h.arms):
        order=np.concatenate([r['ids'][:,j,:32]for r in h.dated])
        old=details(h,b,'previous',m,order,'XIX',None)
        positions['XIX',m]={k:(order[b.i,:k]==b.tn[:,None]).any(1)for k in [1,3,10,32]}
        ticks.extend(old[0])
    assert next(x['active']for x in ticks if x['method']=='pseudo'and x['depth']==10)==82
    with ThreadPoolExecutor(max_workers=min(5,THREADS))as pool:
        for k,(d1,d2,d3,m)in zip(MODES,pool.map(lambda v:study(h,b,tag,paths,v),MODES)):
            ticks.extend(d1);effects.extend(d2);strata.extend(d3)
            for method,shapes in m.items():positions[k,method]=shapes
    for (m,j),entry in positions.items():
        if m=='XIX':continue
        ctrl=[('XIX','pseudo'),('XIX','combined')]
        if m in ('complete','early','regional','sequence','conditional','native'):
            ctrl.extend([('rewired',j),('static',j)])
        if m=='complete':
            ctrl.extend([(key,j)for key in ['early','sequence','regional','control','native','conditional','partial','coverage','frequency']])
        for u,v in ctrl:
            other=positions[u,v]
            for k,x in entry.items():
                if k not in other:continue
                a,c=x,other[k]
                for outcome,mask in [('active',b.na),('weak',b.nw)]:
                    mask=mask[b.new]
                    left,right=a[mask],c[mask]
                    delta=left.astype(float)-right
                    for unit,ix in [('protein',b.tn),('family',b.family[b.new]),('chemical',b.h[b.new])]:
                        effect,lo,hi,n,drop,up,down=diff(delta,ix[mask])
                        comparisons.append(dict(assignment=m,method=j,control=u,reference=v,depth=k,outcome=outcome,
                          cluster=unit,total=len(delta),a=int(left.sum()),b=int(right.sum()),both=int((left&right).sum()),
                          gain=int((left&~right).sum()),lost=int((right&~left).sum()),delta=effect,lo=lo,hi=hi,
                          groups=n,omission=drop,up=up,down=down))
                    if outcome=='active' and k in (1,10,32,128) and j in NAMES+['novel','priority','inductive_equal']:
                        for label,where in [('all',np.ones(len(mask),bool)),('unmapped',~b.mapped[b.new]),
                             ('no_domain',~b.links[b.new,0]),('structures',b.pdb[b.new].astype(bool)),
                             ('no_links',~b.links[b.new].any(1)),('novel',~b.dated[b.new])]:
                            subset=mask&where
                            comp.append(dict(assignment=m,method=j,control=u,reference=v,depth=k,subgroup=label,
                              positives=int(subset.sum()),both=int((subset&a&c).sum()),only_new=int((subset&a&~c).sum()),
                              only_reference=int((subset&~a&c).sum()),either=int((subset&(a|c)).sum()),
                              proteins=int(np.unique(b.tn[subset&a&~c]).size)))
    target=ROOT/dest
    target.mkdir(parents=True,exist_ok=True)
    tables={k:write(target/(k+'.tsv'),v)for k,v in [('nomination',ticks),('competition',effects),
       ('subsets',strata),('contrasts',comparisons),('complement',comp)]}
    print('DONE',receipt(target/'verified.json',dict(code=sha(__file__),observations=EVENT,known=KNOWN,
          inputs=releases,table_hashes=tables,counts=[len(v)for v in [ticks,effects,strata,comparisons,comp]],
          n=len(h.year),positive=int((b.count>0).sum()),active=int(b.na.sum()),weak=int(b.nw.sum()),
          incumbent=dict(map10=b.base.map10,active=int(b.base.a.sum()),weak=int(b.base.w.sum())),
          seconds=round(time.monotonic()-stamp,2))))
if __name__=='__main__':run(*sys.argv[1:])
