"""Cross-fitted kinase reader. Authenticate every fitted artefact before review."""
import numpy as np
import json,os,sys
from pathlib import Path
import approved22 as u
import assess22 as study
from io22 import sha,load,log,note,save
from recover22 import SEEDS,ROUTES
BASELINE='19b139cd724d14dddcd5b3abe0f821b10952bc34e249ed4c7c6a13e6a261128f'
BUILDER='692df3bae0c16b8c2e1011436d79b337418196724a9712690368ef1221e94d04'
def read(key,mode):
    ledger={}
    output=np.full((len(SEEDS),3,3,947,424),np.nan,'f')
    assert sha(Path(__file__).with_name('recover22.py'))==BUILDER
    for fold in u.b.FOLDS:
        with np.load(u.b.FILES/'surface.npz',allow_pickle=False)as src:
            ix=src['held_'+fold]
        for k,seed in enumerate(SEEDS):
            p=u.OUTPUT/key/mode/fold/f'{seed}.json'
            q=u.MODEL/key/mode/fold/str(seed)
            a=json.loads(p.read_bytes())
            c=a['cfg']
            assert c['code']==(BASELINE if ROUTES[mode][0]=='none' else BUILDER) and c['fold']==fold and c['epochs']==24
            assert c['mode']==mode and c['seed']==seed and c['nested']==u.NESTED
            assert c['screen']==u.SCREEN and c['basis']==u.DOSE
            assert not a['application_labels'] and len(a['weights'])==3
            assert (c['support']is None)==(ROUTES[mode][0]=='none')
            assert all(sha(q/n)==h for n,h in a['weights'].items())
            ledger[f'{fold}_{seed}']=sha(p)
            v=load(p.with_suffix('.npz'),a['scores'])
            np.testing.assert_array_equal(v['idx'],ix)
            for j,name in enumerate(['rank','logit','dose']):
                buffer=output[k,j]
                assert np.isnan(buffer[:,ix]).all()
                buffer[:,ix]=v[name]
    assert np.isfinite(output).all()
    return output,ledger

def main(key,target,*modes):
    if not modes:modes=list(ROUTES)
    combined={}
    signatures={}
    for m in modes:
        x,signatures[m]=read(key,m)
        for j,kind in enumerate(('full','logit','dose')):
            z=x[:,j]
            combined[m+'_'+kind]=study.aggregate([a for seed in z for a in seed])
        for i,s in enumerate(SEEDS):
            combined[m+'_s'+str(s)]=study.aggregate(x[i,0])
        for i,epoch in enumerate([12,18,24]):
            combined[m+'_e'+str(epoch)]=study.aggregate(x[:,0,i])
        log('PROVED',m)
        del x
    target=u.OUTPUT/target
    references=study.references()
    for m in modes:
        for wt in (.22,.50):
            combined[f'pool_{m}_{wt}']=(1-wt)*study.std(references['receptor'])+wt*combined[m+'_full']
    primary=['reconstruct','topology','spatial','residual','composite','potency','admission','moments']
    fused=[m for m in primary if m in modes]
    for kind in ['full','logit','dose']:
        combined['merged_'+kind]=study.aggregate([combined[m+'_'+kind]for m in fused])
    combined['pool_quarter']=.75*study.std(references['receptor'])+.25*combined['merged_full']
    combined['pool_half']=study.aggregate([references['receptor'],combined['merged_full']])
    pairs=[('reconstruct','base'),('spatial','topology'),('single','scrambled'),('spatial','single'),
        ('spatial','redistributed'),('spatial','neighbour'),('composite','no_imputation'),
        ('composite','only_identity'),('composite','contrast'),('composite','reconstruct'),
        ('admission','composite'),('potency','composite'),('moments','topology'),('residual','topology')]
    links=[(a+'_'+k,b+'_'+k)for a,b in pairs if a in modes and b in modes for k in ['full','dose']]
    study.evaluate(target,combined,references,signatures,links)
if __name__=='__main__':main(*sys.argv[1:])
