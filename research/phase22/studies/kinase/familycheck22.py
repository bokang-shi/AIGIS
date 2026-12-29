"""Direct family-identity control for the six blocked kinase schedules."""
from pathlib import Path
import hashlib,sys
import numpy as np
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from reassign22 import u,a,load,save,signed,sha,note,norm,log,receptor_and_forecasts

PIN='b0b20dd16c9bdf099c2e4607b84b7f111b090f9684eec6919dfcf01c5f5e0176'
TRIALS=255


def run(name):
    src=u.OUTPUT/'kReassignA'
    dest=u.OUTPUT/name
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'issued.json').exists()
    inputs=signed(src/'verified.json',PIN)
    previous=signed(src/'locked.json',inputs['locked'])
    out=load(src/'forecasts.npz',previous['table'],
             ['tournament','tight','multiscale_12','family_12','receptor_12'])
    base,reg=receptor_and_forecasts()
    x=base['tournament'].astype('d')
    assert np.array_equal(x,out['tournament'])
    order=np.argsort(-x,axis=1,kind='stable')
    r=np.argsort(order,axis=1,kind='stable')
    _,group,count=np.unique(reg.family,return_inverse=True,return_counts=True)
    group=group.ravel();degree=count[group]
    assert len(group)==424 and len(count)==106
    original=np.equal.outer(group,group)

    def field(adj,k):
        vals=adj[order[:,:k]].sum(1,dtype='f8')-(r<k)
        return norm(vals/np.where(r<k,k-1.,k))

    v=field(original,4)
    assert np.array_equal((x+.12*v).astype('f'),out['family_12'])
    avg=np.mean([field(original,k)for k in (2,4,8,16)],axis=0)
    cond=out['tight'].astype('d')-x
    joint=out['multiscale_12'].astype('d')-x
    messages={
        'family_average':.12*avg,
        'both_scales':.06*avg+.5*joint,
        'different_scales':.06*v+.5*joint,
        'coupled':.12*v+.5*cond,
        'coupled_full':.12*v+cond,
        'coupled_average':.12*avg+cond,
        'split_support':np.where(v>0,.12*v,.5*cond),
        'conditional_tail':.12*v+np.where(r<4,0.,cond),
        'alignment':.12*v+np.where(v*cond>0,.5*cond,0.),
        'separate_sources':.12*v+np.where(np.abs(v)<.5,joint,0.),
        'three_sources':.08*avg+.5*joint+.5*cond}
    for key,delta in messages.items():
        out[key]=(x+delta).astype('f')
    store=save(dest/'forecasts.npz',**out)
    rng=np.random.default_rng(8821463)
    tasks=[]
    parts=[np.flatnonzero(degree==v)for v in np.unique(degree)]
    for kind in ['global','degree']:
        for i in range(TRIALS):
            q=np.arange(len(group))
            for ids in ([q.copy()]if kind=='global' else parts):
                q[ids]=rng.permutation(ids)
            tasks.append((kind+'_'+str(i).zfill(3),q))
    def draw(task):
        name,p=task
        owners=group[p]
        mat=np.equal.outer(owners,owners)
        if name.startswith('degree'):assert np.array_equal(mat.sum(1),degree)
        t=(x+.12*field(mat,4)).astype('f')
        n=int((mat!=original).any(1).sum())
        return name,t,n,hashlib.sha256(t.tobytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=10) as workers:
        controls={k:(t,n,h)for k,t,n,h in workers.map(draw,tasks)}
    signature=note(dest/'locked.json',dict(parent=PIN,bank=store,labels=False,
        protocol=sha(Path(__file__).with_name('FAMILY.md')),code=sha(__file__),
        controls={k:(n,h)for k,(t,n,h)in controls.items()}))
    paired=[(k,z)for k in out for z in ['tournament','family_12','tight']if k!=z]
    paired.extend([(k,z)for k in ['family_12','multiscale_12'] for z in ['ppb3_mean','ppb4_max']])
    ref=a.references()
    a.evaluate(dest,out,ref,dict(locked=signature),paired)
    d=u.observed();rows=[]
    for key,(v,n,h) in controls.items():
        sub=[]
        u.b.series(sub,d.y,v,d.published,d.study,key)
        rows.extend(dict(**item,changed_partners=n)for item in sub)
    assert len(rows)==TRIALS*2*7
    u.b.table(dest/'controls.tsv',rows)
    note(dest/'verified.json',dict(summary=sha(dest/'summary.json'),n=len(rows),
        controls=sha(dest/'controls.tsv'),locked=signature,complete=True,development=True))
    log('FAMILIES',len(rows),len(out))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    with threadpool_limits(2,user_api='blas'):run(sys.argv[1])
