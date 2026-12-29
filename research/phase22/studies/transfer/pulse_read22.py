"""Issue equal-cost admissions and combine unfamiliar orders before outcome access."""
from pathlib import Path
import sys,time,json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import pulse22 as p
from pulse22 import ROOT,THREADS,HOME,log,read,receipt,save,SET,historical,stamp,sha
from compare22 import EVENT,diff,outcomes,sparse_stats,write
from support_read22 import nominations,prices,score,KNOWN
from support22 import reduce
PIN='f189dc163aab86360d5369477616857291a58090306ec931326345800eec582c'
OLD='0985584d6a67a8393c5a26a53def94077727b5c7e746ca27d46482b1c24e399d'
def orders(h,source):
    names,v,_,ref=nominations('mediatedA',h)
    assert ref==OLD and sha(p.__file__)==PIN
    preceding=v[:,names.index('year_lift')].copy()
    anchor=v[:,names.index('duet')].copy()
    del v
    table={'annual':preceding,'duet':anchor}
    scores={};inputs={};slices=[]
    for y in range(2021,2024):
        file=ROOT/source/f'{y}.json'
        inputs[str(y)]=sha(file)
        cert=json.loads(file.read_bytes())
        cfg=cert['cfg']
        assert cfg['cohort']==SET and cfg['version']==PIN and cfg['year']==y and not cfg['labels']
        assert cfg['inputs']==sha(p.MODEL/source/'signed.json')and cfg['plan']==sha(p.PLAN)
        assert cfg['axis']==sha(ROOT/'clockA'/f'{y}_-1.json')
        z=read(file.with_suffix('.npz'),cert['packet'])
        np.testing.assert_array_equal(z.row,h.row[h.year==y])
        np.testing.assert_array_equal(z.risk,h.dated[y-2021]['risk'])
        assert stamp(z.prior)==cfg['prior']and z.names.tolist()==cert['names']
        assert z.orders.shape==(len(z.row),len(z.names),32)
        assert z.scores.shape==(len(z.row),len(z.names),4)and np.isfinite(z.scores).all()
        assert np.isin(z.orders,z.risk).all()and (np.diff(np.sort(z.orders,axis=-1),axis=-1)>0).all()
        if slices:assert np.array_equal(slices[0].names,z.names)
        slices.append(z)
    for n,k in enumerate(slices[0].names):
        table[str(k)]=np.concatenate([t.orders[:,n]for t in slices])
        scores[str(k)]=np.concatenate([t.scores[:,n]for t in slices])
    assert len(table)==24
    return table,scores,inputs

def merge(x,y,a,b):
    out=[];strength=[]
    for k in range(0,len(x),256):
        rows=np.column_stack([x[k:k+256],y[k:k+256]])
        key=np.arange(len(rows),dtype='i8')[:,None]*p.AXIS
        distinct,q,r,u=reduce(rows)
        sortkey=key+np.where(np.arange(distinct.shape[1])[None,:]<np.bincount(q)[:,None],distinct,p.AXIS)
        # A padded row ending at 20429 must not tie the next row's first target.
        key2=np.arange(len(rows),dtype='i8')[:,None]*(p.AXIS+1)
        sortkey=sortkey-key+key2
        loc=np.searchsorted(sortkey.ravel(),key2+rows)
        x0=np.zeros_like(distinct,dtype='f')
        w=(7./(7.+np.arange(32))).astype('f')
        np.add.at(x0.ravel(),loc,np.broadcast_to(np.r_[w*a,w*b],rows.shape))
        order=np.argsort(-x0,axis=1,kind='stable')[:,:32]
        vals=np.take_along_axis(x0,order,1)
        assert (vals>0).all()
        out.append(np.take_along_axis(distinct,order,1).astype('i2'))
        strength.append(np.column_stack((vals[:,0],vals[:,0]-vals[:,1],vals[:,0]-vals[:,9],vals[:,0]*0)))
    return np.concatenate(out),np.concatenate(strength)

def choose(a,w,signal,year):
    margin=a[:,5:]*np.array([1.5,1.4,1.3,1.2,1.1])-.05*w[:,5:]
    pos=(9-np.argmin(margin[:,::-1],axis=1)).astype('i1')
    assert np.all((pos>=5)&(pos<10))
    i=np.arange(len(year));risk=w[i,pos];cost=a[i,pos]
    yield 'first','all',pos,np.ones(len(i),bool)
    yield 'first','low',pos,cost<.004
    def standard(x):
        return (x-x.mean())/max(.001,x.std())
    for size in [500,2000,7016]:
        groups=[np.flatnonzero(year==y)for y in [2021,2022,2023]]
        counts=np.diff(np.r_[0,np.rint(np.cumsum([len(ix)for ix in groups])*size/len(i)).astype(int)])
        answer={k:np.zeros(len(i),bool)for k in ['price','profile','margin','utility']}
        for ids,count in zip(groups,counts):
            high,gap,broad,static=signal[ids].T
            focus=standard(high)+.32*standard(gap)+.28*standard(broad)
            safe=.09*standard(risk[ids])-48*cost[ids]
            score={'price':-cost[ids],'profile':focus,'margin':standard(gap)+safe,
                'utility':focus+safe-.16*standard(static)}
            for rule,vector in score.items():
                answer[rule][ids[np.argsort(-vector,kind='stable')[:count]]]=True
        for rule,take in answer.items():
            assert int(take.sum())==size
            yield 'first',rule+'_'+str(size),pos,take

def run(source,dest):
    start=time.monotonic();h=historical()
    outputs,signals,pins=orders(h,source)
    keys=list(outputs)
    a,w=prices(h)
    for key in ('full_inverse','full_direct','control_inverse','donor_inverse','full_inverse_query',
                'function_inverse','region_inverse','sequence_inverse','opportunity'):
        for ratio in (.42,1.):
            name='mix_'+key+'_'+str(ratio)
            outputs[name],signals[name]=merge(outputs['annual'],outputs[key],1.,ratio)
    dec={};choices={}
    for k,order in outputs.items():
        assert not (order[:,0,None]==h.known).any()
        if k not in signals:signals[k]=np.zeros((len(h.row),4),'f')
        assert order.shape==(len(h.row),32)
        dec[k]=list(choose(a,w,signals[k],h.year))
        choices[k]=dict(order=stamp(order),signal=stamp(signals[k]),
             placements={v:stamp(np.where(z,t,-1).astype('i1'))for _,v,t,z in dec[k]})
    path=ROOT/dest;path.mkdir(exist_ok=True,parents=True)
    assert not (path/'verified.json').exists()
    lock=receipt(path/'issued.json',dict(grader=sha(__file__),version=PIN,inputs=pins,
         previous=OLD,price=KNOWN,rows=stamp(h.row),positions=choices,labels=False))
    log('LOCKED',lock)
    b=outcomes(h)
    summary=[];admit=[];paired=[];union=[]
    def grade(k):
        return score(h,b,k,outputs[k],dec[k])
    with ThreadPoolExecutor(max_workers=min(THREADS,9)) as pool:
        for m,n in pool.map(grade,list(outputs)):
            summary.extend(m);admit.extend(n)
    assert [r['active']for r in summary if r['method']=='annual'and r['depth']==10]==[121]
    for depth in (1,3,10,32):
        actual={k:(order[b.i,:depth]==b.tn[:,None]).any(1)for k,order in outputs.items()}
        for name,batch in [('earlier',['annual','duet']),('static',keys[2:5]),('aligned',
                 ['full_direct','full_inverse','function_inverse','region_inverse','sequence_inverse']),
                 ('real',[k for k in keys if not any(x in k for x in ('donor','control','query'))]),
                 ('all',keys)]:
            found=np.logical_or.reduce([actual[k]for k in batch])
            flag=np.zeros_like(b.na);flag[b.new]=found
            stats=sparse_stats(flag,b.na,b.t,b.family)
            union.append(dict(pool=name,depth=depth,methods=len(batch),weak=int((flag&b.nw).sum()),**stats))
        for key in actual:
            refs=['annual','opportunity']
            if key=='full_inverse':refs+=['donor_inverse','control_inverse','full_inverse_query','full_direct']
            if key.startswith('mix_full_inverse_0.'):
                refs+=['mix_donor_inverse_0.42','mix_control_inverse_0.42','mix_full_inverse_query_0.42']
            for ref in refs:
                if key==ref:continue
                for label,mask in [('active',b.na),('weak',b.nw)]:
                    x=actual[key][mask[b.new]];y=actual[ref][mask[b.new]]
                    for axis,g in [('family',b.family),('group',b.h)]:
                        estimate,lo,hi,groups,omit,up,down=diff(x.astype('d')-y,g[mask])
                        paired.append(dict(method=key,reference=ref,metric=label,axis=axis,depth=depth,n=len(x),
                           recovered=int(x.sum()),ref=int(y.sum()),gained=int((x&~y).sum()),lost=int((~x&y).sum()),
                           delta=estimate,lo=lo,hi=hi,clusters=groups,worst=omit,up=up,down=down))
    rows=dict(ranks=summary,exchange=admit,paired=paired,ceiling=union)
    files={k:write(path/(k+'.tsv'),x)for k,x in rows.items()}
    signed=receipt(path/'verified.json',dict(code=sha(__file__),inputs=pins,issued=lock,tables=files,
                  registration=SET,observations=EVENT,methods=len(outputs),seconds=time.monotonic()-start))
    log('COMPLETE',signed)
    for d in (1,10,32):
        log('TOP',max((x for x in summary if x['depth']==d),key=lambda r:r['active']))
    log('COMBINED',max(admit,key=lambda r:r['net']))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
