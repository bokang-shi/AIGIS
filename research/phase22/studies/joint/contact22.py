"""Matched refit of supplied-library contacts under relation reassignment.

Common contact candidates are the signed, role-omitted molecular neighbours.
All fits learn whether the two histories share a measured protein. Additional
supervised alternatives distinguish active recurrence and sign conflict.
"""
from pathlib import Path
import sys,os,hashlib,time,json,gc
import numpy as np
import lightgbm as lgb
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"native"))
from io22 import log,note,sha,save,signed,THREADS,HOME,provenance

BASE=Path(os.environ['XX'])
TRAIN='116cb87b12b34ecd1c024b3bcfceb1155929e1a9fd3a3646ac96dd18c2f77579'
ORIGINAL=Path('joint/pair_learners/116cb87b12b34ecd/frozen')
STAMPS=['68002b910c2678e25e763e623e8003fe03208a32dead40111af405afca786e30',
'051dfac5b42d0f0272932895f0da7654d4bba4b5f3bfd7ac2be846f07f9bc32c',
'60701a03b94b64b6c60e217534df64f9e72dc28a6a3b1a6be59acc9b0bcf2fdc',
'e056619c50ab40455a7efbd92f24a3c61365b0523c5402810c756f23641fb384']
LAYOUTS=['official','hash96','near96','spread96','hash512']
ARMS={'main':'reports','move':'reassigned','base':'carrier','tanimoto':'chemical','chem24':'chemical',
      'active':'reports','no_conflict':'reports','shared_sign':'reports','rare':'reports'}
def mount():
    root=BASE/'releases'/TRAIN[:16]
    assert sha(root/'SHA256SUMS')==TRAIN
    for row in (root/'SHA256SUMS').read_text().splitlines():
        d,name=row.split('  ',1)
        assert sha(root/name)==d
    os.environ['SCR']=os.environ['XX_SCR']
    sys.path.insert(0,str(root/'joint'))
    import peer_train20 as engine
    return engine

def train_matrix(e,stage,x,k):
    use,answers,group=e.training(x,k)
    assert not (x.fold[use]==k).any() and not use[15874]
    n=use.sum()*len(e.base.TRAIN)*2*e.edges.K
    matrix=np.empty((n,e.edges.WIDTH),'f2')
    fields={label:np.empty(n,'f')for label in ['y','w','active','consistent','sign','rare','slot']}
    ptr=0;digest={}
    prior=(answers[use]>0).sum(0)
    importance=1./np.sqrt(2+prior)
    for g in range(4):
        if g==k:continue
        for mode in e.base.TRAIN:
            z,pin=e.pairs.restore(stage,x,k,g,mode)
            assert use[z.q].all() and not np.isin(x.group[z.q],x.group[x.fold==k]).any()
            y=answers[z.q]
            obs=e.labels(y,z.left,z.right)
            weights=group[z.q[z.left]]/np.bincount(z.left,minlength=len(z.q))[z.left]
            slot=slice(ptr,ptr+len(z.left));ptr+=len(z.left)
            fields['w'][slot]=weights/len(e.base.TRAIN)
            fields['y'][slot]=obs.measured>0
            fields['active'][slot]=obs.active>0
            fields['consistent'][slot]=(obs.discordant==0)&(obs.measured>0)
            fields['sign'][slot]=(obs.measured-obs.discordant)/np.maximum(1,obs.measured)
            # Record highest inverse-support active shared by both molecules.
            mass=np.zeros(len(z.left),'f')
            a,t=np.nonzero(y>0)
            freq=np.bincount(a,minlength=len(y))
            count=freq[z.left]
            key=np.repeat(np.arange(len(count)),count)
            offsets=np.cumsum(freq)-freq
            h=np.arange(len(key))+(offsets[z.left]-np.cumsum(count)+count)[key]
            target=t[h]
            np.maximum.at(mass,key,importance[target]*(y[z.right[key],target]>0))
            fields['rare'][slot]=np.minimum(1.,mass*5)
            fields['slot'][slot]=z.rank
            matrix[slot]=z.traits
            digest[e.base.stem(k,g,mode)]=pin
    matrix=matrix[:ptr];fields={k:v[:ptr] for k,v in fields.items()}
    fields['w']/=fields['w'].mean()
    assert np.isfinite(matrix).all()
    return matrix,fields,digest

def execute(k,name):
    e=mount()
    record=signed(BASE/'results'/ORIGINAL/f'{k}_reports.json',STAMPS[k])
    stage=e.auth.Stage(tuple(record['stage']),e.pairs.SUBDIR)
    x=e.io.Inputs(raw=False)
    root=HOME/'models/joint'/name/str(k)
    dest=HOME/'results/joint'/name/str(k)
    for path in [root,dest]:path.mkdir(exist_ok=True,parents=True)
    cfg=provenance(__file__);t=time.monotonic()
    M,d,digest=train_matrix(e,stage,x,k)
    assert e.io.sig(d['w'])==record['weights'] and e.io.sig(d['y'])==record['loss']
    assert set(digest)==set(record['inputs']) and all(v==record['inputs'][a]['receipt']for a,v in digest.items())
    assert e.io.sig(np.ascontiguousarray(M[:,e.edges.columns('reports')]))==record['features']
    log('matched',k,M.shape,round(time.monotonic()-t,1))
    models={};info={}
    for arm,scope in ARMS.items():
        cols=e.edges.columns(scope)
        if arm=='main':
            file=BASE/'models'/ORIGINAL/f'{k}_reports.txt'
            assert sha(file)==record['model']
            model=lgb.Booster(model_file=str(file))
            proof=dict(weights=sha(file),outputs=STAMPS[k],columns=list(cols))
        else:
            file=root/(arm+'.txt')
            marker=root/(arm+'.json')
            if marker.exists():
                proof=json.loads(marker.read_text())
                assert proof['weights']==sha(file) and proof['source']==cfg['code']
                model=lgb.Booster(model_file=str(file))
            else:
                key={'active':'active','no_conflict':'consistent','shared_sign':'sign','rare':'rare'}.get(arm,'y')
                valid=d['slot']<e.edges.K if arm=='chem24' else slice(None)
                if arm=='shared_sign':valid=d['y']>0
                values=d[key][valid];w=d['w'][valid].copy()
                if arm in ('shared_sign','chem24'):w/=w.mean()
                model,settings=e.fit(np.ascontiguousarray(M[valid][:,cols]),values,w,THREADS,e.SEED+k)
                model.save_model(str(file))
                proof=dict(weights=sha(file),source=cfg['code'],settings=settings,arm=arm,scope=scope,
                    label=key,frequency=float(np.average(values,weights=w)),rows=len(values),
                    loss=e.io.sig(values),columns=list(cols),seed=e.SEED+k)
                note(marker,proof)
                log('fit',k,arm,round(time.monotonic()-t,1))
        models[arm]=model
        info[arm]=proof
    del M,d;gc.collect()
    held={}
    for mode in LAYOUTS:
        z,source=e.pairs.restore(stage,x,k,k,mode)
        assert (x.fold[z.q]==k).all() and x.clear[z.q].all()
        pred={}
        for arm,model in models.items():
            cols=info[arm]['columns']
            arr=np.ascontiguousarray(z.traits[:,cols],'f')
            pred[arm]=model.predict(arr,num_threads=THREADS).astype('f')
            assert np.isfinite(pred[arm]).all() and 0<=pred[arm].min()<=pred[arm].max()<=1.
        assumed={tag:getattr(z,tag)for tag in ['q','owner','bucket','left','right','rank']}
        rec=save(dest/(mode+'.npz'),**assumed,**pred,direct=z.traits[:,:8])
        held[mode]=dict(source=source,packet=rec,queries=len(z.q),edges=len(z.left))
        log('issued',k,mode,round(time.monotonic()-t,1))
    log('PEER_SEAL',k,note(dest/'summary.json',dict(**cfg,source=TRAIN,pairs=digest,trained=info,held=held,
        role=k,shared_axis=True,test_labels_used=False,seconds=time.monotonic()-t)))
if __name__=='__main__':
    execute(int(os.environ['SLOT'])-1,sys.argv[1])
