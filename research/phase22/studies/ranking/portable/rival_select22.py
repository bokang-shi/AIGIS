"""Apply the held or fresh-input private ranker to an eligible raw request.

Pass only requests which have passed external identity and eligibility
screens. Select the omitted role for a single development library. For a
wholly new request use role=None to average all four on raw logits.
A change can only reorder the already issued ten.
"""
from pathlib import Path
import json,gzip,hashlib
from types import SimpleNamespace as NS
import numpy as np
if __package__:
    from . import rival_order22 as layer
else:
    import rival_order22 as layer
def digest(b):return hashlib.sha256(b).hexdigest()
def load(path,expected,*,role=None):
    import lightgbm as gb
    if role is not None and (type(role)is not int or role not in range(4)):
        raise ValueError('role must be an omitted role or None')
    parent=Path(path);b=(parent/'manifest.json').read_bytes()
    if digest(b)!=expected:raise ValueError('model manifest mismatch')
    doc=json.loads(b)
    cases=range(4)if role is None else (role,)
    models={}
    for task in ('ind','joint'):
        group=doc[task];parts={}
        for k in cases:
            record=group['folds'][str(k)]
            if record['held_signs']!=0:raise ValueError('invalid held-out recording')
            items=record['models']
            if set(items)!={'active','ordinal','weak','risk','preference'}:raise ValueError('heads')
            trees={}
            for key,stamp in items.items():
                path0=parent/(task+str(k))/(key+'.txt.gz')
                block=path0.read_bytes()
                if digest(block)!=stamp:raise ValueError('model hash mismatch')
                trees[key]=gb.Booster(model_str=gzip.decompress(block).decode())
                if trees[key].feature_name()!=group['columns']:raise ValueError('model columns mismatch')
            parts[k]=trees
        models[task]=NS(columns=group['columns'],parts=parts)
    return NS(models=models,role=role)
def issue(model,kind,order,eligible,ids,probability,proposal,prior,*,routes=None,threads=1,enabled=None):
    if kind not in ('independent','joint','community'):raise ValueError('unknown ranking mode')
    joint=kind!='independent'
    if joint and routes is None:raise ValueError('joint inference requires the submitted contacts')
    if not np.isin(order,eligible).all():raise ValueError('off-axis order')
    head=model.models['joint'if joint else'ind']
    panel=layer.build(eligible,ids,probability,proposal,prior,routes=routes if joint else None)
    judged=[layer.predict(panel,trees,head.columns,threads=threads)for trees in head.parts.values()]
    x={k:np.mean([v[k]for v in judged],axis=0,dtype='f')for k in judged[0]}
    pre=x['preference'];rank=x['ordinal']
    if kind=='independent':score=.50*pre+.25*pre+.25*x['risk']
    elif kind=='joint':score=pre
    else:score=.47*rank+.18*pre+.15*rank+.20*x['active']
    return layer.reorder(order,panel.ids,score,weight=.6 if joint else .3,
                         lock=3 if joint else 1,enabled=enabled)
