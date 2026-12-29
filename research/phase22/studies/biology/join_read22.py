"""Decompose a library gain over six factorials with fixed chemical neighbours."""
from pathlib import Path
import sys,os,time,json,itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from join22 import LAYOUTS,OUT,PLAN,GRAPHS,THREADS,KEYS,ARMS,FACTORS,source
from io22 import sha,signed,note,load,save,log
from assessment22 import observations,write
METRIC=('ap','a1','a10','w1','w10','pref','recall')
def load_proof(series,parent):
    bank={}
    expected={KEYS[k]:source(k) for k in ARMS}
    for k in range(4):
        branch=OUT/series/str(k)
        controls=sha(OUT/parent/str(k)/'verified.json')
        for layout in LAYOUTS:
            file=branch/(layout+'.json')
            rec=signed(file,sha(file))
            assert rec['plan']==sha(PLAN) and rec['worker']==sha(Path(__file__).with_name('join22.py'))
            assert rec['contacts']==controls and rec['scope']==layout and rec['role']==k and not rec['labels']
            assert rec['molecular']==expected and rec['orders']==sha(file.with_suffix('.npz'))
            bank[f'{layout}_{k}']=sha(file)
    return bank
def read(series,bank,layout):
    parts=[];d=[]
    for k in range(4):
        f=OUT/series/str(k)/(layout+'.json')
        r=signed(f,bank[f'{layout}_{k}'])
        z=load(f.with_suffix('.npz'),r['orders'])
        axis=z.pop('axis')
        if k:np.testing.assert_array_equal(axis,old)
        else:old=axis
        n=len(z['q'])
        labels=z.pop('bucket');owners=z.pop('owner')
        reps=np.unique(owners,return_index=True)[1]
        size=np.unique(labels[reps],return_counts=True)[1]
        d.append(dict(layout=layout,role=k,queries=n,owners=len(reps),libraries=len(size),
                      smallest=int(size.min()),largest=int(size.max()),policies=len(r['policies'])))
        assert set(z)=={'q',*r['policies']}
        z['role']=np.full(n,k,'i4');parts.append(z)
    assert all(set(x)==set(parts[0])for x in parts)
    i=np.argsort(np.concatenate([x['q']for x in parts]))
    m={name:np.concatenate([x[name]for x in parts])[i]for name in parts[0]}
    q=m.pop('q')
    np.testing.assert_array_equal(q,np.delete(np.arange(18324),15874))
    return m,q,axis,m.pop('role'),d

def contrasts(available):
    # A and B respectively identify the lower- and higher-information levels.
    for a,b in FACTORS:
        name=a+'_'+b
        node='reassign'if a!='direct'else'chem'
        yield name,'molecular',b,a
        for suffix in ('','_safe'):
            low=node+suffix;high='protein'+suffix
            def key(u,v,w):return '__'.join((u,v,w))
            yield name,'total'+suffix,key(b,high,b),key(a,low,a)
            yield name,'fixed_chem'+suffix,key(b,'chem'+suffix,b),key(a,'chem'+suffix,a)
            yield name,'edge_in_aligned'+suffix,key(b,high,b),key(b,low,b)
            yield name,'aligned_receiver'+suffix,key(b,high,b),key(a,high,b)
            yield name,'aligned_sender'+suffix,key(b,high,b),key(b,high,a)
            yield name,'joint_gain'+suffix,key(b,high,b),b
    for m in ('direct','biology','full','augmented'):
        hi='chem'if m=='direct'else'protein'
        base='__'.join((m,hi,m))
        for tag in ('uniform','tanimoto','chem','protein','both','chem_safe','protein_safe','both_safe'):
            other='__'.join((m,tag,m))
            if base!=other:yield m,'against_'+tag,base,other
    for a,b in [('null_union','union'),('augmented.placement','augmented')]:
        yield a+'_'+b,'consensus','__'.join((b,'both',b)),'__'.join((a,'move',a))
    for a,b in [('biology','full'),('full','augmented'),('union','augmented'),('panel.placement','panel')]:
        for tag in ('chem','protein','protein_safe'):
            yield a+'_'+b,'matched_'+tag,'__'.join((b,tag,b)),'__'.join((a,tag,a))
def shapley(scores,p,interval,layout):
    rows=[]
    for a,b in FACTORS:
        low='reassign' if a!='direct' else 'chem'
        for metric in ('ap','a10','w10','pref'):
            use=p.n>0 if metric=='ap'else (p.n>0)&(p.w>0)if metric=='pref'else np.ones(len(p.q),bool)
            def cell(code):
                name='__'.join(((a,b)[code[0]],(low,'protein')[code[1]],(a,b)[code[2]]))
                return scores[name][metric][use].astype('d')
            vals=[np.zeros(use.sum())for _ in range(3)]
            for order in itertools.permutations(range(3)):
                step=[0,0,0];v=cell(step)
                for h in order:
                    step[h]=1
                    nxt=cell(step)
                    vals[h]+=(nxt-v)/6
                    v=nxt
            total=cell([1,1,1])-cell([0,0,0])
            np.testing.assert_allclose(sum(vals),total,rtol=0,atol=2.e-12)
            for key,effect in zip(('recipient','contact','sender','combined'),[*vals,total]):
                rows.append(dict(layout=layout,start=a,end=b,component=key,metric=metric,n=len(total),
                      net=float(effect.sum()),**interval(effect,p.g[use])))
    return rows
def run(unit,series,parent):
    dest=OUT/unit
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'verified.json').exists()
    receipts=load_proof(series,parent)
    stamp=note(dest/'issued.json',dict(worker=sha(__file__),plan=sha(PLAN),receipts=receipts,
        primary='full__protein__full',control='direct__chem__direct',labels=False))
    log('SIGNED',stamp)
    summaries=[];paired=[];shap=[];byrole=[];panels=[];strata=[]
    pool=ThreadPoolExecutor(max_workers=min(12,THREADS))
    for mode in LAYOUTS:
        m,q,axis,k,d=read(series,receipts,mode)
        panels.extend(d)
        if mode==LAYOUTS[0]:
            obs,s,_,_ = observations(q,axis)
            from carrier_eval20 import interval,LATER
            docs=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['distant'])
            p=s.population(obs,np.arange(len(q)),axis)
            ok=p.n>0;both=ok&(p.w>0)
            assert (len(q),ok.sum(),both.sum())==(18323,14631,6119)
            masks={'ap':ok,'recall':ok,'pref':both}
            singleton=np.ones(len(q),bool)
            ind={KEYS[j]:m[KEYS[j]]for j in ARMS}
        np.testing.assert_array_equal(k,p.fold)
        for key,item in ind.items():np.testing.assert_array_equal(m[key],item)
        scores=dict(zip(m,pool.map(lambda v:s.measures(p,v),m.values())))
        for key,values in scores.items():
            row=dict(layout=mode,policy=key,n=len(q),positive=int(ok.sum()),mixed=int(both.sum()))
            for metric in METRIC:
                v=values[metric]
                row[metric]=float(v[masks[metric]].mean())if metric in masks else int(v.sum())
            summaries.append(row)
        shap.extend(shapley(scores,p,interval,mode))
        def compare(job):
            family,kind,key,ref=job
            a=scores[key];b=scores[ref]
            detail=[];aggregate=[];sub=[]
            for metric in METRIC:
                ix=masks.get(metric,singleton)
                v=a[metric].astype('d')-b[metric]
                meta=dict(layout=mode,family=family,comparison=kind,method=key,reference=ref,metric=metric)
                aggregate.append(dict(**meta,n=int(ix.sum()),net=float(v[ix].sum()),a=float(a[metric][ix].mean()),
                     b=float(b[metric][ix].mean()),positive=int((v[ix]>1.e-10).sum()),
                     negative=int((v[ix]< -1.e-10).sum()),**interval(v[ix],p.g[ix])))
                if metric in ('ap','a10','w10','pref'):
                    for role in range(4):
                        subix=ix&(k==role)
                        detail.append(dict(**meta,role=role,n=int(subix.sum()),net=float(v[subix].sum()),
                                       mean=float(v[subix].mean())))
                    if kind in ('total','molecular','joint_gain','fixed_chem','total_safe'):
                        for name,subset in [('distant',docs['distant'][q].astype(bool)),('active_weak',both),
                                ('multiple',p.n>1),('weak_only',(p.n==0)&(p.w>0))]:
                            j=ix&subset
                            if j.any():sub.append(dict(**meta,subset=name,n=int(j.sum()),
                                          net=float(v[j].sum()),**interval(v[j],p.g[j])))
            return aggregate,detail,sub
        for a,r,u in pool.map(compare,contrasts(m)):
            paired.extend(a);byrole.extend(r);strata.extend(u)
        log('SCORED',mode,len(m),next(x['ap']for x in summaries if x['layout']==mode and x['policy']=='full__protein__full'))
    pool.shutdown()
    tables={k:write(dest,k,v)for k,v in dict(summary=summaries,paired=paired,roles=byrole,allocation=panels,
                                         components=shap,subgroups=strata).items()}
    result=note(dest/'verified.json',dict(job=os.environ['PBS_JOBID'],worker=sha(__file__),plan=sha(PLAN),
              tables=tables,issued=stamp,cohort=len(q),positive=int(ok.sum()),molecular=len(ARMS),layouts=len(LAYOUTS)))
    log('SEALED',result)
if __name__=='__main__':run(*sys.argv[1:])
