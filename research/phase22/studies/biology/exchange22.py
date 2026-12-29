"""Build a common immutable offer pool from all-target omitted-role scores."""
from pathlib import Path
import numpy as np
from scipy.special import expit
import sys,os,time
from cohort22 import BASE,FAST,MODELS,N,T,THREADS,sha,load,save,note,log,signed
from io22 import HOME
import contest_send22 as post
from signal_issue22 import anchors,BALANCED,FRONTIER
PLAN=Path(__file__).with_name('EXCHANGE.md')
PANEL='79d9947e31dee8feda0b081eef9f778d6fd604e85b0dba2df47b08df7f864b69'
ORDERS='0f464aec13052f278c4b82b67582b22bf89ef44e7a2a2b27c5fb332a5292b90c'
CERT='11dbf112613f0d6e5b6027498ec75df2ff6c15dbf1e5215eeaa39bf129e34687'
KINDS=('direct','assay','functional','annotation','focus','multiview','combined','matched','placebo')
WIDTH=34
def roster():
    old,q,axis,fold=anchors()
    assert sha(HOME/'inputs/ranking/orders_v12.json')==CERT
    z=load(HOME/'inputs/ranking/orders_v12.npz',ORDERS,['q','axis','target','fold'])
    for k,v in (('q',q),('axis',axis),('fold',fold)):np.testing.assert_array_equal(z[k],v)
    for i,mode in enumerate(('ind','joint')):
        z1=z['target'][:,i]
        np.testing.assert_array_equal(np.sort(z1,1),np.sort(old[mode+'__original'],1))
        np.testing.assert_array_equal(axis[np.searchsorted(axis,z1)],z1)
    return z,old
def packet(k,q,axis):
    a=signed(BASE/'bCReadA/verified.json',PANEL)
    v=signed(BASE/'bCReadA/issued.json',a['issued'])
    assert not v['labels']
    path=BASE/'bPostA'/str(k)/'official.json'
    card=signed(path,v['inputs'][f'official_{k}'])
    assert card['role']==k and not card['labels'] and card['worker']==sha(post.__file__)
    x=load(path.with_suffix('.npz'),card['orders'])
    np.testing.assert_array_equal(q,x.pop('q'));np.testing.assert_array_equal(axis,x.pop('axis'))
    return x,card['proof']
def votes(raw,axis,name,mode):
    panel='ind'if mode=='ind'else 'chem'
    keys=[post.tag(name,panel,h) for h in ('active','contest','penalty','blend','yield','screen')]
    if mode=='joint'and post.extra(name):
        keys.extend(post.tag(name,post.extra(name),h) for h in ('active','contest','penalty','blend','yield','screen'))
    v=np.stack([raw[key]for key in keys],axis=1)
    ids=np.searchsorted(axis,v)
    np.testing.assert_array_equal(axis[ids],v)
    shape=(len(v),T)
    pos=np.arange(len(v))[:,None,None]
    support=[]
    for exp in (0.,1.):
        a=np.zeros(shape,'f')
        np.add.at(a,(pos,ids),(1./(np.arange(1,11)**exp))/len(keys))
        support.append(a)
    return support
def proposals(k,mode,q,axis,initial,raw,proof):
    r=np.arange(len(q))[:,None]
    head=np.searchsorted(axis,initial)
    assert np.array_equal(axis[head],initial)
    a=np.zeros((len(q),T),'f');best=np.zeros_like(a)
    ballot={};scores={}
    for name in KINDS:
        d,v=post.jobs('bCompA',name,k,1283723)
        assert v==proof[name]
        p=load(d/'scores.npz',v['scores'])
        assert tuple(p['heads'])==post.HEADS
        np.testing.assert_array_equal(q,p['q']);np.testing.assert_array_equal(axis,p['axis'])
        z=p['raw'];scores[name]=z
        m,h=votes(raw,axis,name,mode)
        ballot[name]=m,h
        x,b,c,g,s=z.astype('f').transpose(2,0,1)
        # Give assay coverage its own chance to nominate pharmacologically signed pairs.
        value=.22*expit(x)+.13*expit(b)+.18*expit(c)+.24*expit(g)*expit(s)+.07*expit(g)
        new=m*.10+h*.16+value
        if name not in ('matched','placebo'):
            a+=new;best=np.maximum(best,new)
    a=a/7.+.32*best
    a[r,head]=-np.inf
    offer=np.argsort(-a,axis=1,kind='stable')[:,:WIDTH-10]
    ids=np.concatenate([head,offer],axis=1)
    assert (np.diff(np.sort(ids,1),axis=1)>0).all()
    common=[];fields=[]
    def add(name,arr):
        assert arr.shape==(len(q),WIDTH)
        fields.append(name);common.append(arr)
    for name in KINDS:
        z=scores[name][r,ids].astype('f')
        for u,h in enumerate(post.HEADS):add(name+'_'+h,z[:,:,u])
        x,b,c,g,s=z.transpose(2,0,1)
        add(name+'_weak',expit(g)*expit(-s))
        add(name+'_prob',expit(g)*expit(s))
        support,lead=ballot[name]
        add(name+'_votes',support[r,ids]);add(name+'_early',lead[r,ids])
    inputs=np.stack(common,axis=-1)
    assert np.isfinite(inputs).all()
    return axis[ids],inputs.astype('f2'),np.array(fields)
def run(unit,k):
    assert THREADS==20
    z,old=roster()
    here=z['fold']==k
    q=z['q'][here];axis=z['axis']
    dest=BASE/unit/f'role{k}'
    disk=FAST/unit/f'role{k}'
    packet0,cert=packet(k,q,axis)
    for i,mode in enumerate(('ind','joint')):
        stamp=dest/(mode+'.json')
        out=disk/(mode+'.npz')
        if stamp.exists():
            rec=signed(stamp,sha(stamp));assert rec['code']==sha(__file__)and rec['output']==sha(out)
            continue
        ids,x,names=proposals(k,mode,q,axis,z['target'][here,i],packet0,cert)
        pin=save(out,q=q,ids=ids,x=x,names=names)
        h=save(dest/(mode+'.npz'),q=q,ids=ids,axis=axis)
        rec=note(stamp,dict(role=k,pool=h,output=pin,roster=ORDERS,competition=PANEL,
            candidates=WIDTH,mode=mode,code=sha(__file__),job=os.environ['PBS_JOBID'],plan=sha(PLAN),labels=False))
        log('OFFERED',k,mode,len(q),len(names),rec)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2])-1)
