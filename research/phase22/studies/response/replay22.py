"""Recover matched single-seed and early-epoch checks for the ordinal and turnover families."""
from strong_read22 import os,sys,np,ROOT,Path,HERE,CELLS,sha,read,SOURCE,ThreadPoolExecutor,json

SEEDS=[83117,21109,19993,75521]
ARMS=['ordinal','ordinalR','ordinalN','ordinalD','turnover','turnoverR','turnoverN','inverse']
KEYS=[(1,1,'MeanKd'),(1,0,'MarginKd'),(0,1,'MeanKi')]

def run():
    assert sha(HERE/'strong22.py')==SOURCE
    dst=ROOT/'results/response'/os.environ['UNIT']
    dst.mkdir(exist_ok=True,parents=True)
    proof={};values={}
    for ep in [10,32]:
        tasks=[('strongA',arm,j,ep)for arm in ARMS for j in SEEDS]
        with ThreadPoolExecutor(max_workers=min(int(os.environ['THREADS']),len(tasks)))as pool:
            signed=list(pool.map(read,tasks))
        for a,s,_,meta in signed:proof[f'{a}_{s}_{ep}']=meta
        assert sha(HERE/'grade_cells.npz')==CELLS
        with np.load(HERE/'grade_cells.npz')as f:i,j=f['i'],f['j']
        assert len(i)==len(j)==9837
        for arm in ARMS:
            raw=[arr for a,s,arr,_ in signed if a==arm]
            assert len(raw)==len(SEEDS)
            for variant in (['Mean'] if ep==10 else SEEDS+['Mean']):
                v=(np.mean(raw,axis=0,dtype='d') if variant=='Mean' else raw[SEEDS.index(variant)].astype('d'))
                for endpoint,field,name in KEYS:
                    if name=='MeanKi' and arm!='inverse':continue
                    if name!='MeanKi' and arm=='inverse':continue
                    z=v[:,:,endpoint,field]
                    key=f'run{ep}s{variant}_{arm}{name}'
                    values[key]=z[i,j]
                    values[key+'__global']=(z[i,j]-z.mean())/max(z.std(),1.e-7)
                    values[key+'__std']=(z[i,j]-z.mean(1)[i])/z.std(1)[i].clip(1.e-7)
    np.savez_compressed(dst/'issued.npz',**values)
    body=dict(models=proof,index=CELLS,source=sha(Path(__file__)),reader=sha(HERE/'strong_read22.py'),
        count=len(values)//3,sha=sha(dst/'issued.npz'),seeds=SEEDS,epochs=[10,32],job=os.environ['PBS_JOBID'])
    (dst/'issued.json').write_text(json.dumps(body,sort_keys=True,indent=1)+'\n')
    print('ISSUED',len(values)//3,sha(dst/'issued.json'),body['sha'],flush=True)

if __name__=='__main__':run()
