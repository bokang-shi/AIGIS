"""Assess support from explicit chemical series and account for displacement."""
import json,sys,time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import series_issue22 as process
from series_issue22 import (ROOT,PLAN,SET,OLD,THREADS,read,receipt,pin,save,log,sha,stamp,historical)
from compare22 import EVENT,diff,outcomes,sparse_stats,write
from support_read22 import prices,score,KNOWN
from pulse_read22 import choose
def choices(a,w,fields,year):
    yield from choose(a,w,fields[:,:4],year)
    i=np.arange(len(a))
    decision=a[:,5:]-.14*w[:,5:]
    pos=9-np.argmin(decision[:,::-1],axis=1)
    risk=w[i,pos];cost=a[i,pos]
    _,margin,_,prior,context,excess,fun,control,own=fields.T
    lift=context-prior
    support=(excess>.36)&(lift>.025)
    strong=(fun>.20)&(fun>control+.03)
    concordant=(own>.26)&(context>.22)
    active=(fun>control+.06)&(context>prior*1.2)&(margin>.01)
    for name,v in [('support',support),('strong',strong),('evidence',support&strong),
                   ('biology',active),('consensus',concordant|active),('safe',strong&support&(risk>=cost))]:
        for bound in [.001,.004,.012]:
            yield 'risk',name+'_'+str(bound),pos,v&(cost<bound)
def run(series,unit):
    start=time.monotonic();h=historical()
    target=ROOT/unit;target.mkdir(parents=True,exist_ok=True)
    assert not (target/'verified.json').exists()
    year=[];proof={}
    for y in [2021,2022,2023]:
        p=ROOT/series/f'{y}.json';stamp0=sha(p);r=pin(p,stamp0);proof[y]=stamp0
        cfg=r['plan']
        assert cfg['history']==SET and cfg['annual']==OLD and cfg['year']==y and not cfg['labels']
        assert cfg['workers']==sha(process.__file__)and cfg['study']==sha(PLAN)
        z=read(p.with_suffix('.npz'),r['output'])
        if year:np.testing.assert_array_equal(z.names,year[0].names)
        assert r['methods']==len(z.names)==56
        assert z.ids.shape==(r['n'],56,32) and z.signals.shape==(r['n'],56,9)
        assert np.isin(z.ids,h.dated[y-2021]['risk']).all()
        year.append(z)
    np.testing.assert_array_equal(np.concatenate([z.row for z in year]),h.row)
    out={};decisions={};records={}
    a,w=prices(h)
    for j,name in enumerate(year[0].names):
        key=str(name)
        x=np.concatenate([z.ids[:,j]for z in year]);s=np.concatenate([z.signals[:,j]for z in year])
        assert not (x[:,0,None]==h.known).any()and np.isfinite(s).all()
        plan=list(choices(a,w,s,h.year))
        out[key]=x;decisions[key]=plan
        records[key]=dict(order=stamp(x),decisions={d+'_'+k:stamp(np.where(active,indices,-1).astype('i1'))
                                    for d,k,indices,active in plan})
    lock=receipt(target/'issued.json',dict(inputs=proof,labels=False,plan=sha(PLAN),price=KNOWN,code=sha(__file__),
                                annual=OLD,policy=records))
    b=outcomes(h)
    ranks=[];exchanges=[];paired=[];capacity=[]
    def assess(k):return score(h,b,k,out[k],decisions[k])
    with ThreadPoolExecutor(max_workers=min(THREADS,7))as workers:
        for m,n in workers.map(assess,out):ranks.extend(m);exchanges.extend(n)
    assert [r['active']for r in ranks if r['method']=='annual' and r['depth']==10]==[121]
    assert [r['active']for r in ranks if r['method']=='duet' and r['depth']==10]==[109]
    for depth in (1,3,10,32):
        actual={k:(order[b.i,:depth]==b.tn[:,None]).any(1)for k,order in out.items()}
        for name,batch in [('previous',['annual','duet']),('exact',[k for k in out if k.startswith('exact_')]),
                          ('combined',[k for k in out if not k.startswith('moved_')])]:
            found=np.logical_or.reduce([actual[k] for k in batch])
            flag=np.zeros_like(b.na);flag[b.new]=found
            stats=sparse_stats(flag,b.na,b.t,b.family)
            capacity.append(dict(pool=name,depth=depth,methods=len(batch),weak=int((flag&b.nw).sum()),**stats))
        for key in actual:
            if key in ('annual','duet'):continue
            suffix=key.split('_')[1];refs={'annual','moved_'+suffix,'exact_'+suffix,'small_'+suffix}
            for ref in sorted(refs-{key}):
                for label,mask in [('active',b.na),('weak',b.nw)]:
                    x=actual[key][mask[b.new]];y=actual[ref][mask[b.new]]
                    for axis,g in [('family',b.family),('group',b.h)]:
                        estimate,lo,hi,groups,omit,up,down=diff(x.astype('d')-y,g[mask])
                        paired.append(dict(method=key,reference=ref,metric=label,axis=axis,depth=depth,n=len(x),
                           recovered=int(x.sum()),ref=int(y.sum()),gained=int((x&~y).sum()),lost=int((~x&y).sum()),
                           delta=estimate,lo=lo,hi=hi,clusters=groups,worst=omit,up=up,down=down))
    tables={k:write(target/(k+'.tsv'),rows)for k,rows in dict(ranks=ranks,exchange=exchanges,paired=paired,ceiling=capacity).items()}
    signed=receipt(target/'verified.json',dict(code=sha(__file__),issued=lock,plan=sha(PLAN),tables=tables,
        inputs=proof,registration=SET,observations=EVENT,policies=len(out),seconds=time.monotonic()-start))
    log('SEALED',signed)
    log('TOP',max([x for x in ranks if x['depth']==10],key=lambda x:x['active']))
    log('EXCHANGE',max(exchanges,key=lambda x:x['net']))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
