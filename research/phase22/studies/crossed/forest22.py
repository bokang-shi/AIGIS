"""Randomised forests on molecular and receptor landmarks with conditional responses.

No test outcome or held support count is passed to the fitting function. Each
tree set has three supervised channels. The conditional channels subtract the
shrunk training baseline of the anchor before learning a preference for its
partner. This is a double-cold development study, never a production path.
"""
from pathlib import Path
import os,sys,time,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse import load_npz
from scipy.special import logit
from sklearn.ensemble import ExtraTreesRegressor
import sklearn
from threadpoolctl import threadpool_limits
import base20 as b
ROOT=Path(os.environ['XXII'])
b.SCR=Path(os.environ['XX_SCR'])/'crossed'
SIGNATURE={'bindingdb':'38f8cc7deba28e89a042bb090648743e542a3c3819e5962a27050875d541da5a',
           'biosnap':'7ce137c843c5962ea461bed9c8617c8cf047dd5b6264b3b55dee3a7e8ea60c57'}
CHEM=['drug_fp','drug_raw','drug_graph','drug_middle','drug_end']
SEQUENCE=['prot_local','pair_tr','pair_quad','pair_position','pair_curvature','prot_esm','prot_protbert']
BIO=['bio_domain','bio_molecular','bio_pathway','bio_region','bio_cavity','bio_physical','bio_whole']
SOURCES=CHEM+SEQUENCE+BIO+['properties','seq_0','ph']
MODES=['compound','reassigned','aligned','sequence','profile','tree','equal']
FAMILIES=[('regular',180,36),('deep',256,72)]
def cscale(v,a):
    mu=v[a].mean(0);sd=v[a].std(0)
    return np.clip((v-mu)/sd.clip(.0001),-6.,6.)

def coords(axes,drug,prot,xtrain,target,rng):
    n=len(xtrain)
    # Training identities alone define dictionary addresses and paired anchors.
    d0=np.unique(drug[xtrain]);t0=np.unique(prot[xtrain])
    a=rng.choice(d0,size=96,replace=len(d0)<96)
    b0=rng.choice(t0,size=48,replace=len(t0)<48)
    dual=rng.choice(xtrain,size=192,replace=False)
    A=drug[dual];B=prot[dual]
    def rows(keys,cols):return [np.asarray(axes[k][:,cols],dtype='f')for k in keys]
    def local(key,train):
        vals=np.asarray(axes[key],dtype='f')
        # Eliminate constant and invalid columns from the seen partition.
        valid=np.isfinite(vals[train]).all(0)&(vals[train].std(0)>.00001)
        return np.nan_to_num(cscale(vals[:,valid],train),nan=0.)
    prop=local('properties',d0)
    raw=np.column_stack([local('ph',t0),local('seq_0',t0)]).astype('f')
    vectors=rng.standard_normal((raw.shape[1],96),dtype='f')/np.sqrt(raw.shape[1])
    raw=(raw@vectors).astype('f')
    u=np.column_stack(rows(CHEM,a)+[prop])
    seq=np.column_stack(rows(SEQUENCE,b0)+[raw])
    bio=np.column_stack(rows(BIO,b0))
    joint1=cscale(np.mean(rows(CHEM,A),0),d0)
    joint2=cscale(np.mean(rows(SEQUENCE,B),0),t0)
    joint3=cscale(np.mean(rows(BIO,B),0),t0)
    perm=np.arange(len(seq))
    for ids in [t0,np.setdiff1d(perm,t0)]:perm[ids]=rng.permutation(ids)
    assert not np.intersect1d(perm[t0],perm[prot[target]]).size
    return (u,seq,bio,joint1,joint2,joint3,perm),dict(drug=b.digest(a),protein=b.digest(b0),
        dyads=b.digest(dual),permutation=b.digest(perm),projection=b.digest(vectors),train_ids=[len(d0),len(t0)])
def features(obs,drug,protein,pack,arm):
    u,s,r,d,k,l,perm=pack
    a=drug[obs];t=protein[obs]
    w=perm[t] if arm=='reassigned'else t
    out=[u[a]]
    if arm!='compound':
        out.append(s[w])
        if arm!='sequence':out.append(r[w])
    if arm not in ('tree','compound'):
        out.append(d[a]*k[w])
        if arm!='sequence':out.append(d[a]*l[w])
    x=np.column_stack(out).astype('f',copy=False)
    assert np.isfinite(x).all()
    return x

def teach(axis,y):
    n=np.bincount(axis)
    margin=(np.bincount(axis,weights=y)+.45*y.mean())/(n+.45)
    return (y-margin[axis]).astype('d'),n[axis]

def learn(axes,drug,protein,i,j,y,seed,member,which,trees,controls):
    assert len(y)==len(i)and len(y)>250 and len(j)>0
    assert not np.intersect1d(drug[i],drug[j]).size
    assert not np.intersect1d(protein[i],protein[j]).size
    rng=np.random.default_rng(seed)
    pack,anchors=coords(axes,drug,protein,i,j,rng)
    y=y.astype('d')
    a,na=teach(drug[i],y);c,nc=teach(protein[i],y)
    weight=(na+1.)**-.25*(nc+1.)**-.15
    result={}
    samples={}
    for mode in controls:
        X=features(i,drug,protein,pack,mode);Z=features(j,drug,protein,pack,mode)
        size=2 if member==0 else 1
        boot=member==1
        model=ExtraTreesRegressor(n_estimators=trees,n_jobs=1,random_state=seed,max_features=which,
            min_samples_leaf=size,bootstrap=boot,max_samples=.80 if boot else None)
        Y=np.column_stack([y,a,c])
        Ytrain=Y if mode!='profile'else Y*np.array([.18,1.60,1.60])[None,:]
        Ytrain=Ytrain if mode!='tree'else Y*np.array([1.,0.,0.])[None,:]
        w=weight if mode!='equal'else np.ones_like(weight)
        model.fit(X,Ytrain,sample_weight=w)
        # Reuse the same partitions for reporting all three original outcomes.
        est=np.zeros((len(j),3),'d')
        if mode!='tree':
            est=model.predict(Z)
            if mode=='profile':est/=np.array([.18,1.60,1.60])[None,:]
        else:
            # This control has no explicit interaction or preference term.
            # Recover training conditional leaf averages for interpretability.
            for tree in model.estimators_:
                part=tree.apply(X,check_input=False)
                h=tree.apply(Z,check_input=False)
                freq=np.bincount(part,weights=w)
                for k in [1,2]:
                    est[:,k]+=np.bincount(part,weights=w*Y[:,k])[h]/freq[h]
            est/=trees
            est[:,0]=model.predict(Z)[:,0]
        samples[mode]=[int(X.shape[1]),int(sum(h.tree_.node_count for h in model.estimators_))]
        assert np.isfinite(est).all() and est[:,0].min()>=-1e-6 and est[:,0].max()<=1.+1e-6
        result[mode]=est
        del model,X,Z
    return result,anchors,samples

def task(args):
    sd,cell,member=args
    now=time.monotonic()
    z=DATA[sd]
    i,j=b.cut(z['fold'],cell)
    b.disjoint(z,i,j)
    name,count,feat=FAMILIES[member]
    p=DEST/f'{sd}_{cell}_{member}.npz';r=p.with_suffix('.json')
    seed=sd+431*cell+7919*member
    cfg=dict(arm=name,trees=count,max_features=feat,seed=seed,cell=cell,split=sd,code=CODE,
             inputs=PIN,train=b.digest(i),labels=b.digest(z['y'][i]),forecast=b.digest(j))
    if r.is_file():
        card=b.get(r);assert card['cfg']==cfg and card['packet']==b.sha(p)
        return card['seconds']
    values,anchors,sizes=learn(AXES,z['drug'],z['t'],i,j,z['y'][i],seed,member,feat,count,MODES)
    b.save(p,**values,i=i,j=j)
    dt=round(time.monotonic()-now,3)
    b.write(r,dict(cfg=cfg,fit=anchors,complexity=sizes,packet=b.sha(p),seconds=dt,
                   sklearn=sklearn.__version__,held_labels=False,release=os.environ['REL']))
    b.log('RECORDED',p.stem,dt,sizes['aligned'])
    return dt

def main(tag,series,member,start,stop):
    global AXES,DATA,PIN,DEST,CODE
    AXES,PIN=b.views(tag,keys=SOURCES)
    assert PIN==SIGNATURE[tag]
    DATA={s:b.pack(tag,s)for s in b.SEEDS}
    DEST=ROOT/'models/crossed'/series/tag
    DEST.mkdir(exist_ok=True,parents=True)
    CODE=b.sha(Path(__file__))
    work=[(b.SEEDS[i//16],i%16,int(member))for i in range(int(start),int(stop))]
    b.log('PLANNED',tag,len(work),member,sklearn.__version__,CODE)
    with threadpool_limits(1):
        with ProcessPoolExecutor(max_workers=min(b.THREADS,len(work)),mp_context=mp.get_context('fork'))as pool:
            times=list(pool.map(task,work,chunksize=1))
    b.log('DONE',tag,member,len(times),round(sum(times),2))

if __name__=='__main__':main(*sys.argv[1:])
