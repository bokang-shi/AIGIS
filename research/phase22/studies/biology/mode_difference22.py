"""Attribute changes in AP to returned active occurrences, retaining common denominators.

This arithmetic comparison neither fits a policy nor gives counterfactual causal
effects. A shared active's credit also depends on other hits ahead of it.
"""
import sys
import numpy as np
from direct_replay22 import h,sha,labels,table,curve,paired,Audit,bands

SOURCE='6d0fe9d6e72e1db9cdc9c19ce12eb85f4ecebeee2d60f2129d74d10ef9b450e3'
METHODS={
 'xx':('ind_xx','joint_xx'),
 'replay':('ind_replay','joint_replay'),
 'maximum':('ind_primary_maximum','joint_high_rescue_maximum'),
 'budget':('ind_budget_maximum','joint_budget_rescue_maximum'),
 'conservative':('ind_budget_cautious','joint_budget_rescue_cautious')}


def reverse(a,x,y,k):
    left=x[:,:k];right=y[:,:k]
    match=(left[:,:,None]==right[:,None,:])
    same=match.any(axis=2)
    other=match.any(axis=1)
    assert (same.sum(1)==other.sum(1)).all()
    def value(z,common):
        tag=labels(a,z)
        good=(tag==1);bad=(tag==-1)
        credit=good*np.cumsum(good,axis=1)/np.arange(1,k+1)[None,:]/np.maximum(1.,a.yes[:,None])
        return dict(shared=(common*credit).sum(1),exclusive=((~common)*credit).sum(1),
            missing=(good&(~common)).sum(1),weak=(bad&(~common)).sum(1),
            total=credit.sum(1),observed=good.sum(1),hit=good.any(1).astype('i'))
    l,r=value(left,same),value(right,other)
    credit=r['total']-l['total']
    common=r['shared']-l['shared']
    exchange=r['exclusive']-l['exclusive']
    assert np.allclose(credit,exchange+common,rtol=0,atol=1.e-13)
    assert np.array_equal(r['observed']-l['observed'],r['missing']-l['missing'])
    na=r['missing']-l['missing'];nw=r['weak']-l['weak']
    upside=np.minimum(k,a.yes)
    union=np.minimum(k,l['observed']+r['missing'])
    assert (union<=upside).all()
    return dict(ap=credit,shared=common,exchange=exchange,active=na,weak=nw,
                hit=r['hit']-l['hit'],recall=na/np.maximum(1,a.yes),
                joint_only=r['missing'],ind_only=l['missing'],
                new_weak=r['weak'],lost_weak=l['weak'],overlap=same.sum(1),
                shared_set=same.all(1),same_order=(left==right).all(1),
                joint_oracle=r['observed']/np.maximum(1,a.yes),
                union_oracle=union/np.maximum(1,a.yes),ind_ap=l['total'],joint_ap=r['total'])


def main(name):
    src=h.OUT/'early/choicesA';dest=h.OUT/'early'/name
    receipt=h.file(h.check(src/'verified.json',SOURCE))
    prior=h.file(h.check(src/'locked.json',receipt['locked']))
    keys=sorted(set(x for v in METHODS.values()for x in v))
    orders=h.read(h.check(src/'orders.npz',prior['packet']),*keys)
    assert all(h.sig(x)==prior['orders'][k]for k,x in orders.items())
    assert receipt['labels']==h.BANK and not receipt['reserved']
    a=Audit()
    metrics={}
    for key,x in orders.items():
        h.checkorder(x,np.flatnonzero(a.ok))
        metrics[key]=curve(a,x)
    rows=[];effects=[];balance=[];records={}
    views=bands(a)
    for model,(i,j) in METHODS.items():
        for k in range(1,11):
            f=reverse(a,orders[i],orders[j],k)
            records[model,k]=f
            assert np.allclose(f['ap'],(metrics[j]['ap']-metrics[i]['ap'])[:,k-1])
            for scope,mask in views.items():
                keep=mask&a.pos
                if not keep.any():continue
                key=dict(policy=model,k=k,scope=scope)
                meta=dict(n=int(mask.sum()),n_pos=int(keep.sum()))
                r=dict(**key,**meta)
                for v in ('ind_ap','joint_ap','joint_oracle','union_oracle','shared','exchange','ap','hit','recall'):
                    r[v]=f[v][keep].mean()
                for v in ('joint_only','ind_only','active','new_weak','lost_weak','weak','shared_set','same_order'):
                    r[v]=f[v][mask].sum()
                r['avg_common']=f['overlap'][mask].mean()
                r['better']=(f['ap'][keep]>1.e-10).sum()
                r['worse']=(f['ap'][keep]<-1.e-10).sum()
                rows.append(r)
                if k not in (1,3,10):continue
                fields=['ap','shared','exchange','active','weak','hit','recall']
                if model!='xx':
                    for key0 in ['ap','weak','active']:
                        f['change_'+key0]=f[key0]-records['xx',k][key0]
                        fields.append('change_'+key0)
                for metric in fields:
                    filt=mask if metric.endswith(('active','weak'))else keep
                    y=paired(f[metric][filt],a.groups[filt])
                    effects.append(dict(**key,metric=metric,**{q:y.get(q)for q in
                        ('n','groups','delta','lo','hi','equalgroup','up','down','minusbest','minusthree')}))
                for price in (0.,.25,.5,1.,2.):
                    v=f['active']-price*f['weak']
                    y=paired(v[mask],a.groups[mask])
                    balance.append(dict(**key,**meta,penalty=price,
                        net=v[mask].sum(),lo=y.get('lo',np.nan)*mask.sum(),hi=y.get('hi',np.nan)*mask.sum()))
    dest.mkdir(exist_ok=False,parents=True)
    result={k:table(dest,k,z)for k,z in [('components',rows),('paired',effects),('cost',balance)]}
    stamp=h.report(dest/'verified.json',dict(code=sha(__file__),source=SOURCE,bank=h.BANK,tables=result,
          choices=METHODS,production=False,reserved=False,selection=True))
    print('Verified',sha(dest/'verified.json'),len(rows),len(effects),len(balance))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1].isalnum()
    main(sys.argv[1])
