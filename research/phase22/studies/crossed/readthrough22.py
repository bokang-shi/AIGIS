"""Estimate transfer effects when the auxiliary population is disjoint on both axes.

All intercepts, projections and contrasts for the recipient use the training
intersection only. Four sign representations share a single fitting procedure.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os,sys,time
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_limits
import base20 as b
from separate22 import ROOT,ARCH,CARD,rows
SOURCE='00723438214b894bddad794808502eb7205b586ec4d6163a7a92ebf2342ce98d'
TYPES=['reference','presence','signed','permuted','conditional','profile','combined','drug','protein']
def unpack(tag,atlas):
    p=ARCH/atlas/tag
    manifest=b.get(p/'signed.json')
    assert manifest['tag']==tag and manifest['control']==CARD and not manifest['recipient_outcomes']
    assert manifest['version']==SOURCE==b.sha(Path(__file__).with_name('separate22.py'))
    assert manifest['donor']!=tag and b.sha(p/'atlas.npz')==manifest['atlas']
    x=b.array(p/'atlas.npz')
    assert all(list(x[k].shape)==s for k,s in manifest['matrices'].items())
    return x,b.sha(p/'signed.json')
def scale(x,train):
    u=x[train];sd=u.std(0,keepdims=True)
    z=(x-u.mean(0,keepdims=True))/sd.clip(1.e-5)
    return np.where(sd>.00001,z.clip(-5.,5.),0.).astype('f')
def shrink_axis(x):
    return x/np.sqrt(np.float32(x.shape[1]))
def features(block,d,p,i,j,rng,rank):
    ids=np.r_[i,j]
    ai=d[ids];aj=p[ids]
    a=np.unique(d[i]);b0=np.unique(p[i])
    # The two held axes never contribute landmarks.
    landmarks=rng.choice(len(i),rank,replace=False)
    l=d[i[landmarks]];r=p[i[landmarks]]
    trial=np.arange(len(i))
    refs={}
    direct={}
    def entry(label,role,training,which,landmarks):
        raw=block[role+'_'+label]
        if label!='reference':raw=.70*raw+.30*block[role+'_'+label+'_other']
        w=rows(scale(raw,training))
        u=w@w[landmarks].T
        return scale(u[which],trial),w[which]
    for label in ('reference','presence','signed','permuted','conditional'):
        left,lc=entry(label,'d',a,ai,l)
        right,rc=entry(label,'t',b0,aj,r)
        refs[label]=left,right,lc,rc
        direct[label]=(lc*rc).sum(1)
    a0=block['d_rates'];b1=block['t_rates']
    rates=[scale(a0,a)[ai],scale(b1,b0)[aj]]
    # Within-protein and within-drug offsets can transfer differently.
    # Keep explicit single-axis references and paired interactions.
    context=scale(np.column_stack([block['ax_'+k][ai,aj] for k in ('rate','support','reported','positive')]),trial)
    def combine(names,weights):
        # Landmark columns address the same molecules or receptors. SVD
        # axes of separate tasks have no common orientation. Combine only
        # homologous landmarks and keep the latent blocks orthogonal.
        for n,blocks in enumerate(zip(*(refs[k]for k in names))):
            if n<2:yield sum(w*v for v,w in zip(blocks,weights))
            else:yield np.column_stack([np.sqrt(np.float32(w))*v for v,w,k in zip(blocks,weights,names) if k!='reference'])
    for label in TYPES:
        if label in refs:
            left,right,lc,rc=refs[label]
            extra=[]
        elif label in ('drug','protein','combined'):
            left,right,lc,rc=combine(['reference','signed','conditional'],[.40,.30,.30])
            extra=[shrink_axis(rates[0]),shrink_axis(rates[1]),.45*context]
        else:
            left,right,lc,rc=combine(['reference','presence'],[.65,.35])
            extra=[shrink_axis(rates[0]),shrink_axis(rates[1]),.45*context]
        if label=='drug':parts=[shrink_axis(left),shrink_axis(rates[0])]
        elif label=='protein':parts=[shrink_axis(right),shrink_axis(rates[1])]
        else:
            align=(left*right if label=='reference' else lc*rc)
            match=scale(left*right,trial)
            parts=[.67*shrink_axis(left),.67*shrink_axis(right),shrink_axis(match),
                   .78*shrink_axis(scale(align,trial)),.30*scale(align.sum(1,keepdims=True),trial)]+extra
        yield label,np.column_stack(parts).astype('f'),direct.get(label,None)
def demean(x,which):
    # Exact within-entity centring. A singleton supplies zero conditional loss.
    _,pos=np.unique(which,return_inverse=True)
    pos=pos.ravel()
    count=np.bincount(pos)
    order=np.argsort(pos,kind='stable')
    ptr=np.r_[0,np.cumsum(count)[:-1]]
    means=np.add.reduceat(x[order],ptr,axis=0)/count.astype('f')[:,None]
    return x-means[pos]
def estimate(x,y,drug,target):
    n=len(y)
    a=x[:n];test=x[n:]
    design=np.column_stack([a,y]).astype('f')
    moments=[]
    for axis in (None,drug,target):
        if axis is None:dx=design
        else:dx=demean(design,axis)
        moments.append(dx.T@dx)
    system=np.stack(moments)
    # Balanced and conditional regressions on identical feature banks.
    values=[]
    for (w,l2) in [([1,0,0],12.),([.30,1.,1.],8.),([.18,2.4,.05],7.),([.18,.05,2.4],7.)]:
        gram=np.tensordot(np.asarray(w,'f'),system,axes=1)
        gram.flat[::len(gram)+1]+=l2
        beta=cho_solve(cho_factor(gram[:-1,:-1],lower=True,check_finite=False),gram[:-1,-1],check_finite=False)
        values.append(test@beta)
    return np.column_stack(values)
def work(args):
    sd,cell,rep=args
    start=time.monotonic()
    z=DATA[sd];i,j=b.cut(z['fold'],cell);b.disjoint(z,i,j)
    key=DEST/f'{sd}_{cell:02d}_{rep}'
    cfg=dict(sd=sd,cell=cell,rep=rep,train=b.digest(i),held=b.digest(j),labels=b.digest(z['y'][i]),code=CODE,source=SIGN)
    seed=rep*174017+sd+cell*3037
    if key.with_suffix('.json').exists():
        pin=b.get(key.with_suffix('.json'))
        assert cfg==pin['cfg'] and pin['issued']==b.sha(key.with_suffix('.npz'))
        return pin['seconds']
    y=z['y'][i].astype('f');y=2.*(y-y.mean())
    output={}
    a=z['drug'];r=z['t']
    for label,x,teacher in features(AXES,a,r,i,j,np.random.default_rng(seed),192):
        output[label]=estimate(x,y,a[i],r[i])
        if teacher is not None:output['ax_'+label]=teacher[len(i):]
    output['external_rate']=AXES['ax_rate'][a[j],r[j]]
    output['external_support']=AXES['ax_support'][a[j],r[j]]
    assert all(len(v)==len(j)and np.isfinite(v).all()for v in output.values())
    f=key.with_suffix('.npz');b.save(f,**output,i=i,j=j)
    dt=round(time.monotonic()-start,3)
    b.write(key.with_suffix('.json'),dict(cfg=cfg,issued=b.sha(f),held_outcomes=False,
                keys=list(output),rows=len(j),train=len(i),seed=seed,seconds=dt))
    if cell%4==0:b.log('SAVED',sd,cell,rep,dt)
    return dt
def run(tag,folder,atlas,repeats,offset='0',stop='96'):
    global DATA,AXES,DEST,CODE,SIGN
    AXES,SIGN=unpack(tag,atlas)
    DATA={sd:b.pack(tag,sd) for sd in b.SEEDS}
    DEST=ROOT/'models/crossed'/folder/tag;DEST.mkdir(exist_ok=True,parents=True)
    CODE=b.sha(Path(__file__))
    tasks=[(b.SEEDS[c//16],c%16,r)for r in range(int(repeats))for c in range(int(offset),int(stop))]
    with threadpool_limits(1):
        with ProcessPoolExecutor(max_workers=min(b.THREADS,len(tasks)),mp_context=mp.get_context('fork'))as pool:
            times=list(pool.map(work,tasks,chunksize=1))
    b.log('FIT',tag,folder,len(times),sum(times))
if __name__=='__main__':run(*sys.argv[1:])
