"""Paired development-only comparison of changing list order and tail admission.
Run in CPython 3.11. Set AIGIS_PRIVATE to the original runtime base,
AIGIS_ACTIVE to commit 2e76b84..., and pass an unused destination.
No inference, fitting, forecast changes or access to reserved outcomes.
"""
import os,sys,csv,hashlib,json
from pathlib import Path
import numpy as np
from fractions import Fraction
assert __debug__ and len(sys.argv)==2
root=Path(os.environ['AIGIS_ACTIVE'])/'research/phase22/studies/biology'
def checksum(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert checksum(root/'direct_replay22.py')=='43ec822691d7a6770791f0bd57e3b21c9808a529201177e730910ce2992b9e4c'
sys.path.insert(0,str(root))
from direct_replay22 import h,Audit,curve,labels,table,paired
dst=Path(sys.argv[1])
src=h.OUT/'early/choicesA'
pin='6d0fe9d6e72e1db9cdc9c19ce12eb85f4ecebeee2d60f2129d74d10ef9b450e3'
rec=h.file(h.check(src/'verified.json',pin))
assert rec['post_selection'] and not rec['production'] and not rec['reserved'] and rec['labels']==h.BANK
prior=h.file(h.check(src/'locked.json',rec['locked']))
with h.check(src/'scores.tsv',rec['tables']['scores']['sha256']).open(encoding='utf8') as stream:
    scores={r['policy']:r for r in csv.DictReader(stream,delimiter='\t')}
assert len(scores)==36
order=h.read(h.check(src/'orders.npz',prior['packet']),*sorted(scores))
assert all(h.sig(x)==prior['orders'][k]==scores[k]['digest'] for k,x in order.items())
audit=Audit()
assert len(audit.pos)==21856 and audit.pos.sum()==18164
allq=np.ones(len(audit.pos),bool)
plans=dict(ind=['ind_xx','ind_primary_maximum','ind_budget_maximum','ind_budget_cautious'],
           joint=['joint_xx','joint_high_rescue_maximum','joint_budget_rescue_maximum','joint_budget_rescue_cautious'])
eff=[];changed=[];edges=[];checks=[]
def add(mode,case,left,right,k,name,values,mask,aggregate):
    a=values[mask].astype('d')
    z=paired(a,audit.groups[mask])
    t=len(a) if aggregate else 1
    eff.append(dict(mode=mode,case=case,control=left,alternative=right,k=k,metric=name,
        queries=len(a),groups=z['groups'],delta=t*z['delta'],lo=t*z['lo'],hi=t*z['hi'],
        plus_queries=int((a>1.e-10).sum()),minus_queries=int((a< -1.e-10).sum()),
        groups_up=z['up'],groups_down=z['down'],delta_excluding_best_three_groups_per_query=z['minusthree']))
for mode,policies in plans.items():
    old,peak,short,guard=policies
    curves={}
    for name in policies:
        raw=order[name]
        h.checkorder(raw,np.flatnonzero(audit.ok))
        val=curve(audit,raw)
        s=scores[name]
        assert abs(val['ap'][audit.pos,9].mean()-float(s['map10']))<1.e-12
        for k in [1,3,10]:
            assert all(val[m][:,k-1].sum()==int(s[j+str(k)]) for m,j in [('active','a'),('weak','w')])
        curves[name]=val
    h.eq(np.sort(order[peak],axis=1),np.sort(order[short],axis=1))
    h.eq(order[short][:,:3],order[guard][:,:3])
    for k in [1,3,10]:
        pools={}
        for name,line in scores.items():
            if name.startswith(mode+'_'):
                point=int(line['a'+str(k)]),int(line['w'+str(k)])
                pools.setdefault(point,[]).append(name)
        for a,w in sorted(pools,key=lambda x:-x[1]):
            # Utility is active minus lambda times weak. Unobserved is neutral.
            if any(b>=a and v<=w and (b,v)!=(a,w) for b,v in pools):continue
            lo=max([Fraction(0)]+[Fraction(b-a,v-w)for b,v in pools if v>w])
            hi=min([Fraction(b-a,v-w)for b,v in pools if v<w],default=None)
            best=max(pools[a,w],key=lambda j:float(scores[j]['map10']))
            edges.append(dict(mode=mode,k=k,active=a,weak=w,optimal_for_some_penalty=hi is None or hi>=lo,
              lower=lo,upper=hi if hi is not None else 'infinite',best_map_policy=best,policies='|'.join(pools[a,w])))
    for case,left,right in [('order',peak,short),('admission',short,guard),('both',peak,guard),('vs_XX',old,guard)]:
        l,r=curves[left],curves[right]
        for k in [1,3,10]:
            ix=k-1
            a=r['active'][:,ix]-l['active'][:,ix]
            w=r['weak'][:,ix]-l['weak'][:,ix]
            for key,z in [('active',a),('weak',w),('net_quarter',a-w*.25),('net_unit',a-w)]:
                add(mode,case,left,right,k,key,z,allq,True)
            add(mode,case,left,right,k,'ap',r['ap'][:,ix]-l['ap'][:,ix],audit.pos,False)
            x=order[left][:,:k];y=order[right][:,:k]
            common=x[:,:,None]==y[:,None,:]
            lost=~common.any(axis=2);gained=~common.any(axis=1)
            assert np.array_equal(lost.sum(1),gained.sum(1))
            entry=dict(mode=mode,case=case,k=k,control=left,alternative=right,
              order_changed=int(np.any(x!=y,axis=1).sum()),sets_changed=int(lost.any(1).sum()))
            for tag,policy,m in [('left_only',x,lost),('right_only',y,gained)]:
                z=labels(audit,policy)[m]
                for sign,name in [(1,'active'),(-1,'weak'),(0,'unknown')]:
                    entry[tag+'_'+name]=int((z==sign).sum())
            assert entry['right_only_active']-entry['left_only_active']==a.sum()
            assert entry['right_only_weak']-entry['left_only_weak']==w.sum()
            changed.append(entry)
    for j in policies:
        checks.append(scores[j])
dst.mkdir(exist_ok=False,parents=True)
manifest={n:table(dst,n,v) for n,v in [('operating_points',checks),('contrasts',eff),('changes',changed),('frontier',edges)]}
h.report(dst/'verified.json',dict(method=checksum(__file__),source=pin,bank=h.BANK,post_selection=True,
    development=True,reserved=False,tables=manifest,plans=plans))
print('Verified',checksum(dst/'verified.json'),len(eff),len(changed),len(edges))
