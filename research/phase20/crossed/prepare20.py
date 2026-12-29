"""Materialise response-free views for the two double-exclusion source studies."""
from pathlib import Path
import os, time, json
import numpy as np
from threadpoolctl import threadpool_limits
from reference19 import D, ROOT, SEEDS, pack, sha, get, array
import votes19
import centre19

SCR=Path(os.environ["SCR"])/"crossed"/"axes_a"
RUN=Path(os.environ["XX"])/"crossed"/"axes_a"

def write(path,doc):
    path.parent.mkdir(exist_ok=True,parents=True)
    f=path.with_suffix(".partial")
    f.write_text(json.dumps(doc,indent=1,sort_keys=True,allow_nan=False)+"\n")
    f.replace(path)

def materialise(tag):
    output=SCR/tag
    receipt=RUN/(tag+".json")
    output.mkdir(parents=True,exist_ok=True)
    identity={f:sha(ROOT/f)for f in ['prepare20.py','votes19.py','kernel19.cpp','reference19.py','centre19.py','manifest.json','intrinsic.json','catalogue_rows.json','sets.json']}
    if receipt.exists():
        rec=get(receipt)
        assert rec['source']==identity
        if all((output/(name+'.npy')).is_file() and sha(output/(name+'.npy'))==q['sha256'] for name,q in rec['arrays'].items()):
            print("Validated",tag,len(rec['arrays']))
            return
    tin=time.time()
    src=get(ROOT/'manifest.json')[tag+'.npz']
    a=D/(tag+'.npz')
    assert a.stat().st_size==src['bytes'] and sha(a)==src['sha256']
    z=pack(tag,SEEDS[0])
    raw,seq=votes19.features(tag,votes19.setup())
    bio,quality,ok=centre19.catalogue(tag,z)
    arrays={}
    def save(k,values):
        x=np.asarray(values,dtype='<f4',order='C')
        assert np.isfinite(x).all(),k
        p=output/(k+'.npy')
        q=p.with_suffix('.partial')
        with q.open('wb')as stream:
            np.save(stream,x,allow_pickle=False)
        q.replace(p)
        arrays[k]={'sha256':sha(p),'shape':x.shape}
        print(tag,k,x.shape,round(time.time()-tin,2),flush=True)
    for k,x in raw.items():
        save('drug_'+k,x)
    for k,x in seq.items():
        save('prot_'+k,x)
    for k,x in bio.items():
        save('bio_'+k,x)
    save('meta',quality)
    save('linked',ok)
    b=D/(tag+'_intrinsic.npz')
    assert sha(b)==get(ROOT/'intrinsic.json')[b.name]['sha']
    n=len(ok)
    for archive,keys in [(b,['curvature','position']),(a,['tr','quad'])]:
        for k,x in array(archive,keys).items():
            if x.ndim==1:
                t=np.zeros((n,n),'f')
                i,j=np.triu_indices(n)
                t[i,j]=x
                t[j,i]=x
                x=t
            assert x.shape==(n,n)
            save('pair_'+k,x)
    with np.load(a,allow_pickle=False)as f:
        for i,g in enumerate(f['graph'].transpose(1,0,2)):
            if i!=1:
                save('drug_graph'+str(i),votes19.gram(g))
        save('properties',np.nan_to_num(f['properties'].astype('f')))
        save('seq_0',np.nan_to_num(f['esm'][:,0].astype('f')))
        save('seq_1',np.nan_to_num(f['esm'][:,1].astype('f')))
        save('ph',np.nan_to_num(f['ph'].astype('f')))
    info=dict(source=identity,arrays=arrays,rows=len(z['y']),mapped=int(ok.sum()),
              ligand=votes19.CHEM[tag],registry=centre19.MAPPING,source_sha=sha(a),
              intrinsic=sha(b),job=os.environ['PBS_JOBID'],seconds=time.time()-tin)
    write(receipt,info)
    print('READY',tag,sha(receipt),round(time.time()-tin,2),flush=True)

if __name__=='__main__':
    with threadpool_limits(int(os.getenv('THREADS',2))):
        for tag in ('bindingdb','biosnap'):
            materialise(tag)
