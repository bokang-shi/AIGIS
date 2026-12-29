"""Validate forecast provenance and compare both discovery budgets on 2022 and 2023."""
import numpy as np
from pathlib import Path
import time,os,sys
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import forward22 as model
from forward22 import (PLAN,COUNT,ROOT,SCR,HOME,THREADS,MODES,stamp,save,read,receipt,sha,pin,
                       bank,log,SET,EVENT)
from compare22 import historical,outcomes,sparse_stats,diff,write
MODEL='299acbe51d6941090a8a6f4878c10664ad8b32e18eb6110e2d5558ead01d8d01'
def packet(unit,parent,year):
    state=ROOT/unit/f'{year}.json';sig=sha(state);m=pin(state,sig)
    d=m['cfg']
    assert d['code']==MODEL==sha(model.__file__) and d['year']==year and d['plan']==sha(PLAN)
    assert not d['receiving_labels'] and d['maximum_training_year']<year and d['training_table']==EVENT
    for y in range(2021,year+1):assert sha(ROOT/parent/f'{y}.json')==d['inputs'][str(y)]
    assert all(a['year']<year and not a['receptor_intersection']and not a['chemical_intersection']
        for a in d['calibration'])
    for name,data in m['models'].items():
        if 'skipped'in data:continue
        p=HOME/'models/discovery'/unit/str(year)/name
        trained=pin(p.with_suffix('.json'),data['config'])
        assert trained['setup']['train']==d and data['weight']==sha(p.with_suffix('.txt'))==trained['model']
    a,stamp0=bank(parent,year);assert stamp0==d['inputs'][str(year)]
    z=read(SCR/unit/f'{year}.npz',m['forecast'])
    return a,vars(z),dict(signature=sig,sample=d['calibration'],keys=m['issued'])
def scale(x,mask):
    w=mask.sum(1,keepdims=True)
    avg=(x*mask).sum(1,keepdims=True)/w
    var=((x-avg)**2*mask).sum(1,keepdims=True)/w
    return ((x-avg)/np.sqrt(var+.01)).clip(-6.,6.)
def policies(a,z):
    ok=a.valid
    x=a.x.astype('f')
    rank=x[:,:,:24];vote=x[:,:,24:30];c=x[:,:,30:68:2];above=x[:,:,31:68:2]
    broad=.44*rank[:,:,0]+.32*rank[:,:,14]+.15*rank[:,:,1]+.09*vote[:,:,0]
    credited=.50*rank[:,:,3]+.25*rank[:,:,7]+.25*rank[:,:,6]
    evidence=rank[:,:,[0,1,2,3,4,5,6,7,8,14,15,19]].mean(2)
    within=c[:,:,[0,1,4,5,7,11,14,17]].mean(2)
    inside=above[:,:,[0,1,4,5,7,11,14,17]].mean(2)
    shift=rank[:,:,14]-rank[:,:,23]
    age=rank[:,:,8]-rank[:,:,12]
    opportunity=a.lookup[a.ids,0]
    def signal(v):return scale(v,ok)
    yield 'vote',signal(evidence)
    yield 'mutual_vote',signal(broad)
    yield 'support',signal(credited)
    yield 'unusual',signal(within)
    yield 'tail',signal(inside)
    yield 'excess',signal(evidence)-.32*signal(opportunity)
    yield 'rarity',signal(broad)+.38*signal(within)
    yield 'concordance',.66*signal(broad)+.34*signal(credited)
    yield 'correction',signal(broad)+.21*signal(shift)+.16*signal(age)
    def grid(value):
        out=np.zeros_like(broad)
        out[ok]=value;return out
    for mode in MODES:
        if mode+'_active'not in z:continue
        x1=grid(z[mode+'_active']);x2=grid(z[mode+'_rare'])
        score=.6*x1+.4*x2
        y=signal(score)
        yield mode+'_direct',score
        yield mode+'_balanced',y+.52*signal(broad)
        yield mode+'_light',signal(broad)+.22*y
        yield mode+'_broad',.47*y+.22*signal(credited)+.31*signal(broad)
        yield mode+'_primary',.62*y+.38*signal(broad)
        if mode+'_weak'in z:
            v=grid(z[mode+'_weak'])
            yield mode+'_signed',signal(score-.48*v)+.32*signal(broad)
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
    methods=[k for k in books[0]if k in books[1]]
    assert 'annual'in methods and 'mutual'in methods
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
    def study(method):
        addr=np.concatenate([x[method] for x in books]) if method!='pool'else np.concatenate(capacity)
        ranks=[];contrasts=[];exchanges=[]
        for k in ([1,3,10,32]if method!='pool'else[COUNT]):
            hit=(addr[z,:k]==t[:,None]).any(1)
            found=np.zeros_like(b.na);found[use]=hit
            for period,scope in scopes.items():
                act=b.na&scope;w=b.nw&scope
                stats=sparse_stats(found,act,b.t,b.family)
                ranks.append(dict(period=period,method=method,depth=k,active_total=int(act.sum()),
                   weak_total=int(w.sum()),weak=int((found&w).sum()),**stats))
            if k not in (1,10,32):continue
            for ref in ['annual','mutual','receptor_primary','moved_primary']:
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
            for key,rows0 in zip(tables,result):tables[key].extend(rows0)
    signatures={k:write(p/(k+'.tsv'),rows0)for k,rows0 in tables.items()}
    meta=dict(plan=sha(PLAN),code=sha(__file__),issued=proof,tables=signatures,observations=EVENT,years=[2022,2023],
              methods=len(methods),test_rows=len(ix),positive=int(eligible.sum()),seconds=time.monotonic()-start)
    log('VERIFIED',receipt(p/'verified.json',meta))
    log('PEAK',max((r for r in tables['ranks'] if r['period']=='forward'and r['depth']==10),key=lambda r:r['active']))
if __name__=='__main__':
    with threadpool_limits(1):main(*sys.argv[1:])
