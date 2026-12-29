"""Compare the issued secondary policies with the v12 originals."""
from pathlib import Path
import os,sys,time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from exchange22 import ORDERS,WIDTH,N,T,BASE,sha,save,note,load,log,signed,roster,THREADS
import budget22 as source
from budget22 import SAFE as PLAN
from assessment22 import observations,write
from signal_read22 import METRICS,ANCHORS

def run(unit,series):
    dest=BASE/unit
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'verified.json').exists()
    z,old=roster()
    q=z['q'];axis=z['axis'];fold=z['fold']
    cards={};banks={}
    for i,name in enumerate(('ind','joint')):
        file=BASE/series/(name+'.json')
        cards[name]=sha(file)
        rec=signed(file,cards[name])
        assert rec['version']==ORDERS and rec['mode']==name and not rec['labels']
        assert rec['plan']==sha(PLAN)and rec['code']==sha(source.__file__)
        a=load(file.with_suffix('.npz'),rec['issued'])
        for f in ['q','fold','axis']:np.testing.assert_array_equal(a.pop(f),z[f])
        board=a.pop('deck')
        assert set(a)==set(rec['policies']) and board.shape==(N,WIDTH)
        np.testing.assert_array_equal(board[:,:10],z['target'][:,i])
        assert np.all(np.diff(np.sort(board,1),axis=1)>0)
        banks[name]=board,a
    issued=note(dest/'issued.json',dict(controls=ORDERS,inputs=cards,plan=sha(PLAN),labels=False))
    obs,v,_,_=observations(q,axis)
    from carrier_eval20 import interval,LATER
    p=v.population(obs,np.arange(N),axis)
    np.testing.assert_array_equal(fold,p.fold)
    extra=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['groups','distant'])
    np.testing.assert_array_equal(p.g,extra['groups'][q])
    flag=extra['distant'][q].astype(bool)
    good=p.n>0;both=good&(p.w>0);everyone=np.ones(N,bool)
    assert (int(good.sum()),int(both.sum()),int(p.n.sum()),int(p.w.sum()))==(14631,6119,18125,13099)
    masks=dict(ap=good,recall=good,pref=both)
    total=dict(ap=18164,pref=6481,recall=18164)
    values=[];tests=[];roles=[];contrasts=[];capacity=[];special=[]
    subsets={'all':everyone,'multiple':p.n>1,'distant':flag,'mixed':both,
             'weak_only':(p.w>0)&~good,'one':p.n==1}
    for mode,(board,orders) in banks.items():
        row=np.arange(N)[:,None]
        labels=p.y[row,board]
        vet=labels>0;harm=labels<0
        keep=board[:,:10]
        m0=v.measures(p,old[mode+'__original'])
        m1=v.measures(p,keep)
        def full(scores,key):
            mask=masks.get(key,everyone)
            amt=(scores[key][mask].astype('d')-m0[key][mask]).sum()
            return float(ANCHORS[mode][METRICS.index(key)]+amt/total.get(key,1))
        assert abs(full(m1,'ap')-dict(ind=.7795250941,joint=.8245255680)[mode])<2.e-7
        for k,ix in subsets.items():
            active=ix&good
            for j in (10,14,18,26,WIDTH):
                n=vet[:,:j].sum(1)
                weak=harm[:,:j].sum(1)
                ideal=np.minimum(10,n)/p.n.clip(1)
                delta=(ideal-m1['ap'])[active]
                assert (delta>=-1.e-7).all()
                capacity.append(dict(mode=mode,subset=k,width=j,n=int(ix.sum()),positive=int(active.sum()),
                    available=int(n[ix].sum()),slots=int(np.minimum(n[ix],10).sum()),weak=int(weak[ix].sum()),
                    surfaced=int((n[ix]>0).sum()),reachable=int((n[ix]>vet[ix,:10].sum(1)).sum()),
                    map_actual=float(m1['ap'][active].mean())if active.any()else 'NA',
                    ideal_order_and_choice=float(ideal[active].mean())if active.any()else 'NA',
                    full_map_upper=full(m1,'ap')+float(delta.sum())/18164 if k=='all'else 'NA'))
        full_orders={'v12':np.broadcast_to(np.arange(10),(N,10)),**orders}
        def process(item):
            key,idx=item
            if key=='v12':view='reference';name='v12'
            else:view,name=key.split('__')
            actual=board[row,idx]
            score=v.measures(p,actual)
            replaced=idx>=10
            inside=np.zeros((N,WIDTH),bool);inside[row,idx]=True
            displaced=~inside[:,:10]
            selected=inside[:,10:]
            got=(selected&vet[:,10:]).sum(1);lost=(displaced&vet[:,:10]).sum(1)
            bad=(selected&harm[:,10:]).sum(1);avoided=(displaced&harm[:,:10]).sum(1)
            np.testing.assert_array_equal(got-lost,score['a10']-m1['a10'])
            np.testing.assert_array_equal(bad-avoided,score['w10']-m1['w10'])
            tag=dict(mode=mode,view=view,policy=name)
            summary=dict(**tag,changed=int(np.any(actual!=keep,1).sum()),leaders=int((actual[:,0]!=keep[:,0]).sum()),
                      memberships=int(replaced.any(1).sum()),new_slots=int(replaced.sum()),
                      recovered=int(got.sum()),displaced=int(lost.sum()),weak_added=int(bad.sum()),weak_excluded=int(avoided.sum()),
                      latent_added=int(replaced.sum()-got.sum()-bad.sum()),
                      latent_removed=int(replaced.sum()-lost.sum()-avoided.sum()),
                      weak_to_unmeasured=int((replaced&harm[:,:10]&(p.y[row,actual]==0)).sum()),
                      weak_to_active=int((replaced&harm[:,:10]&(p.y[row,actual]>0)).sum()))
            assert summary['weak_to_active']+summary['weak_to_unmeasured']<=summary['weak_excluded']
            rows=[];by=[];strata=[]
            for metric in METRICS:
                mask=masks.get(metric,everyone)
                before=full(m1,metric);after=full(score,metric)
                summary[metric]=after
                x=score[metric].astype('d')-m1[metric]
                change=x[mask]
                a=interval(change,p.g[mask])
                divisor=total.get(metric,1)
                amt=change.sum()/divisor
                assert abs(after-before-amt)<1.e-7
                rows.append(dict(**tag,metric=metric,n=int(mask.sum()),before=before,after=after,change=amt,
                       low=a['low']*len(change)/divisor,high=a['high']*len(change)/divisor,groups=a['groups'],
                       improved=int((change>1.e-9).sum()),lower=int((change< -1.e-9).sum()),net=float(change.sum()),
                       minimum_mean=a['minimum_omission'],maximum_mean=a['maximum_omission']))
                if metric in ['ap','a10','w10','pref']:
                    for role in range(4):
                        u=mask&(fold==role)
                        by.append(dict(**tag,metric=metric,role=role,n=int(u.sum()),net=float(x[u].sum()),delta_mean=float(x[u].mean())))
                    if name in ('primary','tight','zero','broad','demand','p16_projection','p16_safe','p28_finish'):
                        for desc,u in subsets.items():
                            use=mask&u
                            if use.any():strata.append(dict(**tag,metric=metric,subset=desc,n=int(use.sum()),net=float(x[use].sum()),
                                                            **interval(x[use],p.g[use])))
            return summary,rows,by,strata
        with ThreadPoolExecutor(max_workers=min(THREADS,8))as pool:
            for summary,rows,by,sub in pool.map(process,full_orders.items()):
                values.append(summary);tests.extend(rows);roles.extend(by);special.extend(sub)
        for key in orders:
            if not key.startswith('aligned__'):continue
            label=key.split('__')[1]
            a=v.measures(p,board[row,orders[key]])
            for ref in ['direct','displaced','biological']:
                b=v.measures(p,board[row,orders[ref+'__'+label]])
                for metric in ['ap','pref','a10','w10']:
                    mask=masks.get(metric,everyone)
                    d=a[metric][mask].astype('d')-b[metric][mask]
                    contrasts.append(dict(mode=mode,policy=label,reference=ref,metric=metric,
                                    n=len(d),change=d.sum()/total.get(metric,1),**interval(d,p.g[mask])))
        log('TOP',mode,max((x for x in values if x['mode']==mode),key=lambda r:r['ap']))
    h={name:write(dest,name,rows)for name,rows in dict(summary=values,effects=tests,roles=roles,
                     subgroups=special,availability=capacity,conditional=contrasts).items()}
    pin=note(dest/'verified.json',dict(tables=h,issued=issued,code=sha(__file__),plan=sha(PLAN),
             stage='fixed_rank_assignment',job=os.environ['PBS_JOBID']))
    log('SEALED',unit,pin)
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
