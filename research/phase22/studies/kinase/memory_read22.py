"""Jointly inspect all issued kinase profiles only after four sealed blocks."""
import sys,json
from pathlib import Path
import numpy as np
import approved22 as u
import assess22 as a
from io22 import sha,signed,load,save,log,note
ACTIVE='885ff62b5ebb3b3a04016d2696f26f62bd98fe8ad2818988fd7bac01a5babd91'
BANK='92e68774f2e9ac22fc293fbe414d3b556260289c685f43f5d3e0c8657fbfeb2e'
def main(tag,label,arms,seeds,epochs):
    dest=u.OUTPUT/label
    receipt={}
    preds={}
    assert sha(Path(__file__).with_name('memory22.py'))==ACTIVE
    for arm in arms.split(','):
        full=[]
        for seed in map(int,seeds.split(',')):
            ids=f'{arm}_{seed}'
            d=u.OUTPUT/tag/ids
            z=np.full((947,424,3,4),np.nan,'f')
            for fold in u.b.FOLDS:
                key=d/(fold+'.json')
                receipt[ids+'/'+fold]=sha(key)
                q=json.loads(key.read_bytes())
                cfg=q['cfg']
                assert cfg['arm']==arm and cfg['seed']==seed and cfg['fold']==fold
                assert cfg['code']==ACTIVE and q['bank']==BANK and q['source']==u.SCREEN
                assert not q['held_measurement_mask'] and q['dose']==u.DOSE and q['prior']==u.NESTED
                assert all(sha(u.MODEL/tag/ids/fold/f)==h for f,h in q['checkpoints'].items())
                data=load(key.with_suffix('.npz'),q['scores'])
                idx=data['idx']
                with np.load(u.b.FILES/'surface.npz')as f:np.testing.assert_array_equal(idx,f['held_'+fold])
                assert np.isnan(z[idx]).all()
                z[idx]=np.stack([data['e'+str(k)]for k in (6,14,epochs)],axis=2)
            assert np.isfinite(z).all()
            full.append(z)
        arr=np.mean(full,axis=0)
        for i,suffix in enumerate(['full','cut','global','dose']):
            preds[arm+'_'+suffix]=a.aggregate([arr[:,:,k,i]for k in range(3)])
        for k,ep in enumerate((6,14,epochs)):preds[f'{arm}_step{ep}']=arr[:,:,k,0]
    ref=a.references()
    for k in ('instance','hit','sparse','quantitative','scratch','sequence','region'):
        if k+'_full'not in preds:continue
        for r in ('receptor','first'):
            for frac in (.25,.55):preds[f'pool_{k}_{r}_{frac}']=(1-frac)*a.std(ref[r])+frac*preds[k+'_full']
    combos=[k+'_full'for k in ['instance','hit','sparse','quantitative']if k+'_full' in preds]
    if combos:
        preds['merged_full']=a.aggregate([preds[k]for k in combos])
        preds['pool_quarter']=.75*a.std(ref['receptor'])+.25*preds['merged_full']
        preds['pool_half']=a.aggregate([ref['receptor'],preds['merged_full']])
    contrasts=[]
    for left,others in [('instance',['rewire','ordinary','unrelated','crossed','absent','achiral','sequence','region']),
                        ('scratch',['scrambled','ligands','limits'])]:
        for right in others:
            for k in ('full','cut','dose'):
                pair=(left+'_'+k,right+'_'+k)
                if set(pair)<=set(preds):contrasts.append(pair)
    a.evaluate(dest,preds,ref,receipt,contrasts)
if __name__=='__main__':main(*sys.argv[1:-1],int(sys.argv[-1]))
