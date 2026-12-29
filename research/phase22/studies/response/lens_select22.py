"""Verify complete matrices before reading public comparison addresses.

The score menu is fixed here. Both the active margin and predicted mean
are available for interval models. Mixed weights are independent of labels.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,json,sys
import numpy as np
from slice22 import ROOT,BASE,HERE,CELLS,sha
FOLDER=Path(os.environ['SCR'])/'response'
SOURCE='24952fb9c97b6432d5c39be77525d1ccd2372b4c32d3780c5c6a82bf99141cfb'
CODES=['Ki','Kd','IC50','EC50']
MIX=[.25,.20,.55,0.]

def read(job):
    tag,arm,seed,ep=job
    key=f'{arm}_{seed}'
    if (arm,seed) in (('pooled',707717),('base',820957),('chemical',987613)):
        tag='lensRecovery'
    base=BASE/tag/key
    p=base/'issued.json'
    x=json.loads(p.read_bytes())
    c=x['cfg']
    assert not x['held_labels'] and c['arm']==arm and c['seed']==seed
    assert c['source']==SOURCE and x['order']==CODES and c['data']==sha(ROOT/'results/response'/c['inputs']/'verified.json')
    assert c['projection']==sha(ROOT/'results/response'/c['number']/'verified.json')
    assert c['plan']==sha(HERE/'CONTRAST.md') and c['layers']==sha(HERE/'field22.py')and c['parent']==sha(HERE/'fraction22.py')
    scores=FOLDER/tag/key/f'epoch{ep}.npy'
    assert sha(scores)==x['archive'][scores.name]
    for k,h in x['checkpoints'].items():assert sha(base/k)==h
    a=np.load(scores,allow_pickle=False,mmap_mode='r')
    assert a.shape==(573,2607,4,3) and np.isfinite(a).all()
    return (arm,seed,a,dict(path=tag,receipt=sha(p),archive=x['archive'][scores.name],fit=x['job'],
           release=x['program'],checkpoint=x['checkpoints'][f'epoch{ep}.pt'],seconds=x['seconds']))

def run(tag,arms,seeds,ep):
    assert sha(HERE/'lens22.py')==SOURCE
    out=ROOT/'results/response'/os.environ['UNIT']
    out.mkdir(exist_ok=True,parents=True)
    tasks=[(tag,a,j,ep)for a in arms for j in seeds]
    with ThreadPoolExecutor(max_workers=min(int(os.environ['THREADS']),len(tasks)))as pool:
        signed=list(pool.map(read,tasks))
    proof={f'{a}_{s}':m for a,s,_,m in signed}
    assert len(proof)==len(tasks)==24
    assert sum(m['path']=='lensRecovery' for m in proof.values())==3
    assert len({m['checkpoint']for m in proof.values()})==24
    assert len({m['archive']for m in proof.values()})==24
    assert sha(HERE/'grade_cells.npz')==CELLS
    with np.load(HERE/'grade_cells.npz')as f:i,j=f['i'],f['j']
    assert len(i)==len(j)==9837
    def extract(arm):
        v=np.mean([arr for a,s,arr,m in signed if a==arm],axis=0,dtype=np.float64)
        values={}
        for l,what in enumerate(['Margin','Mean','Ranking']):
            x=v[:,:,:,l]
            for r,f in enumerate(CODES[:3]+['Mix']):
                name='attentionD'+arm+what+f
                z=x[:,:,r]if f!='Mix'else np.einsum('ijk,k->ij',x,MIX)
                values[name]=z[i,j]
                values[name+'__global']=(z[i,j]-z.mean())/max(z.std(),1.e-7)
                values[name+'__std']=(z[i,j]-z.mean(1)[i])/z.std(1)[i].clip(1.e-7)
        for a,seed,x,_ in signed:
            if a!=arm:continue
            for head in (0,1,2):
                k='attentionD'+arm+['Margin','Mean','Ranking'][head]+'__seed'+str(seed)
                y=np.einsum('ijk,k->ij',x[:,:,:,head],MIX)
                values[k]=y[i,j]
        print('SLICED',arm,len(values)//3,flush=True)
        return values
    with ThreadPoolExecutor(max_workers=min(int(os.environ['THREADS']),len(arms)))as pool:
        all_values={k:v for z in pool.map(extract,arms)for k,v in z.items()}
    np.savez_compressed(out/'issued.npz',**all_values)
    h=dict(conditional_attention=True,models=proof,index=CELLS,source=sha(Path(__file__)),tag=tag,count=sum('__' not in k for k in all_values),
           sha=sha(out/'issued.npz'),seeds=seeds,epoch=ep,formula=MIX,job=os.environ['PBS_JOBID'])
    (out/'issued.json').write_text(json.dumps(h,sort_keys=True,indent=1)+'\n')
    print('ISSUED',sha(out/'issued.json'),h['sha'],flush=True)

if __name__=='__main__':
    tag,models,seeds,epoch=sys.argv[1:]
    run(tag,models.split(','),[int(k)for k in seeds.split(',')],int(epoch))
