"""Evaluate only after all held-study preference forecasts have been sealed."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
import duel22 as d
import assess22 as a
from duel22 import u,sha,signed,load,log,save,note,provenance
import json

PRIMARY='aligned__mixed__light'
def collect(unit):
    proof={};seen=np.zeros(947,int)
    keys=[f'{arm}__{obj}__{seed}' for arm in d.ARMS for obj in d.OBJECTIVES for seed in d.SEEDS]
    fields={k:np.full((947,424),np.nan,'f')for k in keys}
    for fold in u.b.FOLDS:
        root=u.OUTPUT/unit/fold
        path=root/'issued.json'
        proof[fold]=sha(path)
        book=json.loads(path.read_text())
        assert book['fold']==fold and book['inputs']==d.PINS and book['plan']==sha(d.PLAN)
        assert book['base']==u.SCREEN and book['extra']==u.DOSE and book['nested']==u.NESTED
        assert not any(book[k]for k in ('test_mask','held_labels','competitor_features'))
        assert set(book['models'])=={k+'.txt'for k in keys}
        assert all(sha(u.MODEL/unit/fold/f)==h for f,h in book['models'].items())
        assert book['code']['duel22.py']==sha(d.__file__)
        z=load(root/'forecasts.npz',book['forecast'])
        idx=z.pop('idx')
        with np.load(u.b.FILES/'surface.npz',allow_pickle=False)as t:
            np.testing.assert_array_equal(idx,t['held_'+fold])
        seen[idx]+=1
        assert set(z)==set(keys)
        for k,v in z.items():fields[k][idx]=v
    assert np.all(seen==1) and all(np.isfinite(v).all() for v in fields.values())
    return fields,proof

def variants(z,ref):
    r=a.std(ref['receptor'])
    h=d.history()
    effect=h['both__effect']
    shape=h['ensemble__combined']
    base=r+.20*effect
    out={'prior_effect':base,'prior_triads':r+.12*shape,'prior_joined':base+.12*shape}
    for arm in d.ARMS:
        scores={obj:a.aggregate([z[f'{arm}__{obj}__{seed}']for seed in d.SEEDS])for obj in d.OBJECTIVES}
        scores['mixed']=.65*a.std(scores['active'])+.35*a.std(scores['order'])
        for label,t in scores.items():
            name=arm+'__'+label
            v=a.std(t)
            out[name]=v
            out[name+'__light']=r+.20*v
            out[name+'__strong']=r+.60*v
            out[name+'__joint']=base+.2*v
            out[name+'__gated']=base+.26*v/(1+np.exp(np.clip((base-2.2)*2.,-30.,30.)))
    for label in ['light','joint','strong']:
        out['pool_'+label]=a.aggregate([out[k+'__mixed__'+label]for k in ['nested','aligned','projected']])
    return out

def main(unit,dest):
    z,pins=collect(unit)
    ref=a.references()
    fields=variants(z,ref)
    root=u.OUTPUT/dest
    assert not (root/'summary.json').exists()
    p=save(root/'forecasts.npz',**fields)
    pairs=[(PRIMARY,m)for m in ['receptor','prior_effect','ppb3_mean','ppb4_max']]
    for v in ['light','joint','strong']:
        name='aligned__mixed__'+v
        pairs.extend((name,k+'__mixed__'+v)for k in d.ARMS if k!='aligned')
        pairs.extend((name,'aligned__'+k+'__'+v)for k in d.OBJECTIVES)
        pairs.extend((k+'__mixed__'+v,'prior_effect')for k in d.ARMS)
    proof=dict(**provenance(__file__),primary=PRIMARY,prior=d.PINS,inputs=pins,plan=sha(d.PLAN),
               held_labels=False,output=p,models=len(z)*len(pins))
    a.evaluate(root,fields,ref,proof,list(dict.fromkeys(pairs)))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):main(*sys.argv[1:])
