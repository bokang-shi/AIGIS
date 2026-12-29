"""Score sealed query-specific competition estimates on six approved screens."""
import sys
from pathlib import Path
import numpy as np
from competition22 import PLAN,u,sha
from io22 import signed,load
import assess22 as a
def review(parent,name):
    home=u.OUTPUT/parent;dest=u.OUTPUT/name
    assert not (dest/'summary.json').exists()
    token=sha(home/'issued.json');doc=signed(home/'issued.json',token)
    assert doc['code']==sha(Path(__file__).with_name('competition22.py'))
    assert doc['plan']==sha(PLAN) and not doc['receiving_labels']
    pred=load(home/'forecast.npz',doc['forecasts'])
    assert list(pred)==doc['outputs']
    ref=a.references()
    models=dict(pred)
    def pool(z,w):return (1.-w)*a.std(ref['receptor'])+w*a.std(z)
    for key,x in pred.items():
        models['pool_'+key]=pool(x,.15)
        if key.startswith('middle_')and key.endswith(('paired','anchor')):
            models['pool_broad_'+key]=pool(x,.4)
    method='middle_aligned_anchor';key='pool_'+method
    pairs=[(key,v)for v in ['ppb3_mean','ppb4_max','receptor','first','learned_dynamic']]
    for tag in ('paired','anchor'):
        left='middle_aligned_'+tag
        for right in ['middle_'+q+'_'+tag for q in ('unsmoothed','domain','pocket','control','rewired')]+[left+'_null']:
            pairs.extend([(left,right),('pool_'+left,'pool_'+right)])
    receipt={'parent':token,'primary':key,'plan':sha(PLAN)}
    a.evaluate(dest,models,ref,receipt,pairs)
if __name__=='__main__':review(*sys.argv[1:])
