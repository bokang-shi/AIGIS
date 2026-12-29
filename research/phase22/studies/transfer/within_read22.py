"""Recover new discovery scores, check historical slates, seal and evaluate."""
import numpy as np
from pathlib import Path
import time,os,sys
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import within22 as fit
import forward_read22 as earlier
from within22 import (PLAN,ROOT,HOME,SCR,WIDTH,THREADS,stamp,log)
from within22 import sha,receipt,pin,SET,EVENT
from forward22 import read
from forward_read22 import scale,COUNT
from compare22 import historical,outcomes,sparse_stats,diff,write
FIT='686cf1a03db98f343adb455d685fcaf4d13860b7e32916822157fff771495a93'
GRADER='3d3a35bcb4bf86786c7ae29ba580f842b32bda466b6b910b3979ce615489cbe1'
ORIGINAL='f4427132cebac7ba4a452b9cb7a9e5a85ac67687e041a0601af56efd087d6c36'
PRIMARY='specific_target_transfer'

def packet(unit,parent,year):
    assert sha(fit.__file__)==FIT and sha(earlier.__file__)==GRADER
    prior=pin(ROOT/'forwardGradeB/issued.json',ORIGINAL)
    sample=prior['inputs'][str(year)]
    a,z,info=earlier.packet('forwardA',parent,year)
    assert info['signature']==sample['signature']
    state=ROOT/unit/f'{year}.json'
    f=pin(state,sha(state))
    conf=f['setup']
    assert conf['calibration']==sample['sample'] and conf['year']==year
    assert conf['code']==FIT and not conf['held_labels'] and conf['plan']==sha(PLAN)
    for y in range(2021,year+1):assert sha(ROOT/parent/f'{y}.json')==conf['pins'][str(y)]
    assert len(f['models'])==27
    for k,v in f['models'].items():
        path=HOME/'models/discovery'/unit/str(year)/k
        rec=pin(path.with_suffix('.json'),v['card'])
        assert rec['setup']['train']==conf
        assert rec['weight']==sha(path.with_suffix('.txt'))==v['weights']
    d=vars(read(SCR/unit/f'{year}.npz',f['forecast']))
    assert len(d)==9 and all(v.shape==(a.valid.sum(),)and np.isfinite(v).all()for v in d.values())
    return a,(z,d),dict(parent=info,stamp=sha(state),setup=conf,original=ORIGINAL)

def policies(a,z):
    old,new=z
    for k,s in earlier.policies(a,old):
        if k in ('rank_signed','receptor_direct','rank_light','all_primary','rank_primary','receptor_primary'):
            yield k,s
    ids=a.ids[a.valid]
    def grid(x):
        y=np.zeros(a.ids.shape,'f')
        y[a.valid]=x;return y
    def relative(x):
        n=np.bincount(ids,minlength=WIDTH)
        mean=np.bincount(ids,weights=np.exp(np.clip(x,-12.,12.)),minlength=WIDTH)/n.clip(1)
        return grid(np.clip(x-np.log(mean[ids]),-8.,8.))
    f=a.x.astype('f')
    prior=scale(.44*f[:,:,0]+.32*f[:,:,14]+.15*f[:,:,1]+.09*f[:,:,24],a.valid)
    cost=scale(grid(.6*old['receptor_active']+.4*old['receptor_rare']),a.valid)
    signed=scale(grid(.6*old['rank_active']+.4*old['rank_rare']-.48*old['rank_weak']),a.valid)
    for name,v in new.items():
        centered=relative(v)
        within=scale(centered,a.valid)
        base=scale(grid(v),a.valid)
        yield name+'_only',base
        yield name+'_transfer',.53*within+.47*prior
        yield name+'_ranked',.70*base+.30*prior
        yield name+'_shift',.35*within+.45*signed+.20*prior
        yield name+'_strong',.7*within+.3*prior
        yield name+'_pool',.42*within+.38*cost+.20*prior
        yield name+'_cost',.13*within+.82*cost+.05*prior
        yield name+'_weak',.24*within+.16*base+.60*signed
def choices(a,z):
    n=len(a.row);row=np.arange(n)
    value=a.cost[:,5:]-.16*a.penalty[:,5:]
    pos=9-np.argmin(value[:,::-1],axis=1)
    penalty=a.cost[row,pos]
    avoided=a.penalty[row,pos]
    def package(listed,scores):
        assert listed.shape==(n,32)and np.isin(listed,a.risk).all()
        assert (np.diff(np.sort(listed,1),axis=1)>0).all()
        assert np.isfinite(scores).all() and not np.any(listed[:,0,None]==a.resident)
        return (listed.astype('i2'),scores.astype('f'))
    results={}
    for mode in ['prior','annual','mutual']:
        v=getattr(a,mode)
        high=(a.ids==v[:,0,None])&a.valid
        assert np.all(high.sum(1)==1)
        rate=a.x[row,high.argmax(1),24].astype('f')
        results[mode]=package(v,np.column_stack([rate,rate*0.]))
    for name,score in policies(a,z):
        order=np.argsort(-np.where(a.valid,score,-np.inf),1,kind='stable')[:,:32]
        assert np.take_along_axis(a.valid,order,1).all()
        ranks=np.take_along_axis(a.ids,order,1)
        s=np.take_along_axis(score,order,1)
        results[name]=package(ranks,np.column_stack([s[:,0],s[:,0]-s[:,1]]))
    records={};decisions={}
    cost=-50.*penalty+.15*avoided
    for name,(rank,s) in results.items():
        score,margin=s.T
        def standard(x):return ((x-x.mean())/max(.01,x.std())).clip(-8,8)
        priority=standard(score)+.35*standard(margin)
        aux=a.x[row,((a.ids==rank[:,0,None])&a.valid).argmax(1)].astype('f')
        favour=standard(.52*aux[:,3]+.26*aux[:,8]+.22*aux[:,4])
        decisions[name]={}
        for rule,value in [('cost',cost),('confidence',priority+cost),
                           ('biology',priority+cost+.62*favour-.28*standard(aux[:,13]))]:
            idx=np.argsort(-value,kind='stable')
            for c in [100,500,1000,3500]:
                flag=np.zeros(n,'?');flag[idx[:c]]=True;assert flag.sum()==c
                decisions[name][rule+'_'+str(c)]=flag
        records[name]=dict(list=stamp(rank),choice={k:stamp(v)for k,v in decisions[name].items()})
    return records,decisions,pos,{k:v[0]for k,v in results.items()}
def main(parent,trained,unit):
    start=time.monotonic()
    h=historical();p=ROOT/unit;p.mkdir(parents=True,exist_ok=True)
    assert not (p/'verified.json').exists()
    info={};records={};books=[];flags=[];seats=[];capacity=[]
    for year in (2022,2023):
        a,z,info[year]=packet(trained,parent,year)
        ok=h.year==year;np.testing.assert_array_equal(h.row[ok],a.row)
        np.testing.assert_array_equal(h.known[ok],a.resident)
        records[year],g,i,x=choices(a,z);books.append(x);flags.append(g);seats.append(i)
        capacity.append(np.where(a.valid,a.ids,-1).astype('i4'))
        del a,z
    # The older duet list is outside the common pool contract at 32.
    # Its score is already reported in the original rolling study.
    methods=[k for k in books[0]if k in books[1] and k!='prior']
    assert PRIMARY in methods and 'permuted_target_transfer' in methods
    original=pin(ROOT/'forwardGradeB/issued.json',ORIGINAL)
    for year in (2022,2023):
        for name in ('annual','mutual','rank_signed','receptor_direct','all_primary','rank_light'):
            assert records[year][name]==original['records'][str(year)][name],(name,year)
    log('REPLAY',len(methods),12)
    proof=receipt(p/'issued.json',dict(plan=sha(PLAN),source=sha(__file__),languages=methods,inputs=info,
                   records=records,history=SET,labels=False,slot=[stamp(x)for x in seats]))
    log('SIGNED',proof,len(methods))
    b=outcomes(h)
    ix=np.flatnonzero(b.year>2021)
    back=np.full(len(b.year),-1,'i4');back[ix]=np.arange(len(ix))
    assert ix.size==sum(map(len,seats))
    guard=b.end>2021
    use=guard&~b.role
    z=back[b.q[use]];t=b.t[use]
    pos=np.concatenate(seats)
    group=b.group[ix]
    rows=np.arange(len(ix))
    current=b.base.a[ix];other=b.base.w[ix]
    active=current[rows,pos];weak=other[rows,pos]
    eligible=b.count[ix]>0;ap=b.base.ap[ix]
    scopes={'2022':b.end==2022,'2023':b.end==2023,'forward':guard}
    offered=np.concatenate(capacity)
    candidate=(offered[z]==t[:,None]).any(1)
    year=b.year[ix].astype('i8')-2022
    receptor_year=t.astype('i8')+WIDTH*year[z]
    entire=year[:,None]*WIDTH+offered
    opportunities=np.bincount(entire[offered>=0],minlength=2*WIDTH)
    assert (opportunities[receptor_year[candidate]]>0).all()
    def expectation(addr,k,hit,method):
        selected=year[:,None]*WIDTH+addr[:,:k]
        # Mask empty cells before the year offset. A padded -1 from the
        # second year must never become a valid first-year receptor.
        counts=np.bincount(selected[addr[:,:k]>=0],minlength=2*WIDTH)
        if method=='pool':np.testing.assert_array_equal(counts,opportunities)
        assert np.all(counts<=opportunities), (method,k,(counts-opportunities).max())
        assert not np.any(hit&~candidate),(method,k,int((hit&~candidate).sum()))
        return counts[receptor_year]/opportunities[receptor_year].clip(1)*candidate
    def study(method):
        addr=np.concatenate([x[method] for x in books]) if method!='pool'else np.concatenate(capacity)
        ranks=[];contrasts=[];exchanges=[]
        for k in ([1,3,10,32]if method!='pool'else[COUNT]):
            hit=(addr[z,:k]==t[:,None]).any(1)
            found=np.zeros_like(b.na);found[use]=hit
            expected=np.zeros(len(b.na));expected[use]=expectation(addr,k,hit,method)
            for period,scope in scopes.items():
                act=b.na&scope;w=b.nw&scope
                stats=sparse_stats(found,act,b.t,b.family)
                ranks.append(dict(period=period,method=method,depth=k,active_total=int(act.sum()),
                   weak_total=int(w.sum()),weak=int((found&w).sum()),expected_active=float(expected[act].sum()),
                   expected_weak=float(expected[w].sum()),excess_active=float(stats['active']-expected[act].sum()),**stats))
            if k not in (1,10,32):continue
            for ref in ['mutual','receptor_direct','rank_signed','permuted_target_transfer',PRIMARY]:
                if ref==method or ref not in methods:continue
                ctrl=np.concatenate([x[ref]for x in books])
                base=np.zeros_like(b.na);base[use]=(ctrl[z,:k]==t[:,None]).any(1)
                for label,mask in [('active',b.na&guard),('weak',b.nw&guard)]:
                    for axis,grp in [('family',b.family),('chemistry',b.h)]:
                        x=found[mask];y=base[mask]
                        delta,lo,hi,n,omit,up,down=diff(x.astype('d')-y,grp[mask])
                        contrasts.append(dict(method=method,depth=k,reference=ref,axis=axis,
                          metric=label,n=len(x),gained=int((x&~y).sum()),lost=int((y&~x).sum()),
                          difference=delta,low=lo,high=hi,clusters=n,worst=omit,up=up,down=down))
        if method=='pool':return ranks,contrasts,exchanges
        new=addr[z,0]==t
        assert np.unique(z[new]).size==new.sum()
        x=np.zeros(len(ix),'i1');w=x.copy()
        x[z[new]]=b.na[use][new];w[z[new]]=b.nw[use][new]
        candidate=current.copy();candidate[rows,pos]=x
        change=(candidate*np.cumsum(candidate,axis=1)/np.arange(1,11)).sum(1)/np.maximum(1,b.count[ix])-ap
        for key in flags[0][method]:
            select=np.concatenate([a[method][key] for a in flags])
            value,low,high,n,omit,up,down=diff((select*change)[eligible],group[eligible])
            new_hits=new&b.na[use]&select[z]
            plus=int(x[select].sum());minus=int(active[select].sum())
            assert plus==int(new_hits.sum())
            exchanges.append(dict(method=method,rule=key,admitted=int(select.sum()),new=plus,lost=minus,
                net=plus-minus,weak_new=int(w[select].sum()),weak_lost=int(weak[select].sum()),
                targets=int(np.unique(t[new_hits]).size),families=int(np.unique(b.family[use][new_hits]).size),
                before=float(ap[eligible].mean()),after=float(ap[eligible].mean()+value),
                delta=value,low=low,high=high,groups=n,without_one=omit,up=up,down=down))
        return ranks,contrasts,exchanges
    tables={k:[]for k in ['ranks','paired','exchange']}
    with ThreadPoolExecutor(max_workers=min(THREADS,14))as pool:
        for result in pool.map(study,methods+['pool']):
            for heading,rows0 in zip(tables,result):tables[heading].extend(rows0)
    signatures={k:write(p/(k+'.tsv'),rows0)for k,rows0 in tables.items()}
    meta=dict(plan=sha(PLAN),code=sha(__file__),issued=proof,tables=signatures,observations=EVENT,years=[2022,2023],
              methods=len(methods),test_rows=len(ix),positive=int(eligible.sum()),seconds=time.monotonic()-start)
    log('VERIFIED',receipt(p/'verified.json',meta))
    log('PEAK',max((r for r in tables['ranks'] if r['period']=='forward'and r['depth']==10),key=lambda r:r['active']))
if __name__=='__main__':
    with threadpool_limits(1):main(*sys.argv[1:])
