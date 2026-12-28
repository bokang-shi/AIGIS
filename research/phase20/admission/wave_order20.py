"""Single-query decision layer over graph scores and optional native utilities."""
from types import SimpleNamespace as NS
from dataclasses import asdict
import numpy as np
from arc_policy20 import Menu,assign
NAMES=('biology','matched','reassigned','sequence','annotation','panel','union','null_union',
       'direct','rotation','coverage','report','sign','joined')
def rules():
    out={'registered':Menu('biology',protect=3)}
    for kind in ('biology','second','placebo','sequence','annotation','graph','origin','mixed',
                 'rotated','presence','against_direct','direct_only','joint'):
        out[kind+'_open']=Menu(kind)
        out[kind+'_first']=Menu(kind,protect=1)
        out[kind+'_tail']=Menu(kind,protect=3)
    for name in ('biology','matched','panel','union','null_union','direct','rotation','joined'):
        out[name+'_admit']=Menu(admit=name,first=7,odds=4.)
        out[name+'_evidence']=Menu(admit=name,first=6,odds=2.,condition=True,risk=.35)
    return out
def from_arrays(ids,raw,native,utility,current,eligible):
    if raw.shape!=(*ids.shape,len(NAMES)) or ids.ndim!=2 or ids.shape[1]<14:raise ValueError('supplied score packet')
    assert current.shape==(len(ids),10) and utility.shape==native.shape==(len(ids),72)
    assert len(eligible)==2117 and (np.diff(eligible)>0).all() and np.isfinite(raw).all()
    assert ids.min()>=-1 and ids.max()<len(eligible) and (ids>=0).sum(1).min()>=14
    assert (ids[:,:10]>=0).all() and np.isfinite(utility[native>=0]).all()
    np.testing.assert_array_equal(current,eligible[ids[:,:10]])
    mask=ids>=0
    a=np.sort(ids,axis=1)
    assert not np.any((a[:,:-1]>=0)&(np.diff(a,axis=1)==0))
    visible=current[:,:,None]==native[:,None,:]
    assert visible.sum(2).max()<=1
    r=np.arange(len(ids))[:,None]
    good=visible.any(2)
    v=utility[r,visible.argmax(2)].astype('f')
    p=good[:,:-1]&good[:,1:]
    gap=np.where(p,np.maximum(.04,v[:,:-1]-v[:,1:]),.25)
    bound=-np.cumsum(np.column_stack([np.zeros(len(ids),'f'),gap]),axis=1)
    s={name:x for name,x in zip(NAMES,raw.astype('f').transpose(2,0,1))}
    score={**s,'condition':s['sign']}
    diff={key:s[left]-s[right]for key,left,right in (
        ('biology','biology','matched'),('second','biology','reassigned'),
        ('placebo','matched','reassigned'),('sequence','sequence','matched'),
        ('annotation','annotation','matched'),('graph','panel','direct'),
        ('origin','union','null_union'),('mixed','union','panel'),
        ('rotated','biology','rotation'),('presence','biology','coverage'),
        ('against_direct','biology','direct'),('joint','joined','report'))}
    diff['direct_only']=s['direct']-s['direct'][:,:10].mean(1,keepdims=True)
    return NS(r=r,current=current,offer=mask[:,10:],visible=good,id=ids,eligible=eligible,
              curve=score,supply=diff,prior=bound)
def rerank(ids,raw,native,utility,current,eligible):
    d=from_arrays(ids,raw,native,utility,current,eligible)
    outputs={k:assign(d,t)for k,t in rules().items()}
    for name in NAMES:
        rank=np.lexsort((ids,-np.where(ids>=0,d.curve[name],-np.inf)),axis=1)
        outputs['raw_'+name]=eligible[ids[d.r,rank[:,:10]]]
    return outputs
def local(mode,token):
    import admit20 as c
    assert not c.REMOTE
    root=c.STORE/'wave_fit_A'
    if mode=='read':
        from influence20 import assess
        controls=[('raw_biology','raw_'+key)for key in ('matched','reassigned','direct','rotation','coverage','sequence','annotation')]
        controls += [('raw_union','raw_panel'),('raw_union','raw_null_union'),('raw_joined','raw_union'),
          ('registered','placebo_tail'),('biology_open','placebo_open'),('biology_admit','matched_admit'),
          ('biology_evidence','matched_evidence'),('union_admit','null_union_admit'),('origin_open','graph_open')]
        assess(root/'rank',token,controls)
        return
    assert mode=='issue'
    h=c.note(root/'slim.json',token)
    assert not h['labels_opened']and h['names']==list(NAMES)and h['source']==c.code(h['source'])
    m=c.note(c.STORE/'merit_A/registered.json',h['registration'])
    p=c.read(c.pin(c.STORE/'merit_A/registered.npz',m['scores']))
    z=c.read(c.pin(root/'slim.npz',h['scores']))
    c.eq(p['q'],z['q']);c.eq(p['eligible'],z['eligible'])
    c.eq(p['incumbent'],c.anchor()[c.SCORE_KEYS[0]][p['q']])
    def call(sl):
        return rerank(z['ids'][sl],z['prob'][sl],p['ids'][sl],p['utility'][sl],p['incumbent'][sl],p['eligible'])
    orders={}
    for i in range(0,len(p['q']),192):
        sl=slice(i,i+192)
        r=call(sl)
        if i==0:
            orders={k:np.empty((len(z['q']),10),'i2')for k in r}
            for ix in ([11,1,0,11],[0]):
                u=call(ix)
                for k in r:c.eq(u[k],r[k][ix])
        for k,v in r.items():orders[k][sl]=v
    a=c.store(root/'rank/orders.npz',dict(q=z['q'],**orders))
    b=c.save(root/'rank/orders.json',dict(scores=a,models=token,merit=h['registration'],code=h['source'],
             labels_opened=False,signed={k:c.sig(v)for k,v in orders.items()},
             menus={k:asdict(v) for k,v in rules().items()}))
    c.log('GRAPH ORDER',b,a,len(orders))
if __name__=='__main__':
    import sys
    local(*sys.argv[1:])
