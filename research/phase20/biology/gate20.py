"""Blend two molecular posteriors using historical analogues of every contender."""
from pathlib import Path
import os,json,sys,hashlib
import numpy as np
from scipy.special import expit
import attribution20 as prior

HOME=prior.HOME
ROOT=HOME/'results/biology/gate_a'
LATE='nSoloDirect/2de787c116a08603/345477.pbs-8'
PIN='8d6d9d2e1ea89feb7dac472678b42c436e09307f1a0038c0835cc67860e84eb9'
DENSE='raw_clean/0bc87b42a3b8a94a/344655.pbs-8'
HEADS=('direct','protein','scrambled','consensus','relocated','panel')
BASE=HEADS[:4]
def code():
    return {k:prior.sha(Path(__file__).with_name(k))for k in
        ('attribution20.py','closest20.cpp','GATE.md','gate20.py')}

def references(clock,axis):
    file=Path(os.environ['XIX'])/'inputs/independent/profiles'/(clock+'_inputs.npz')
    with np.load(prior.verify(file,prior.HISTORIES[clock]))as x:
        np.testing.assert_array_equal(axis,x['eligible'])
        owner=np.repeat(x['address'],np.diff(x['ptr']))
        r=x['roles'];t=x['target'].astype('i4')
    ca=(r&5)!=0;cn=(r&10)!=0
    pos=(ca&~cn)|((~ca&~cn)&((r&96)==32))
    neg=(~ca&cn)|((~ca&~cn)&((r&96)==64))
    assert t.min()>=0 and t.max()<2117 and not (pos&neg).any()
    refs=[]
    for mask in (pos,neg):
        start=np.r_[0,np.bincount(t[mask],minlength=2117).cumsum()].astype('i4')
        ix=owner[mask][np.argsort(t[mask],kind='stable')].astype('i4')
        assert start[-1]==len(ix)and ix.min()>=0 and ix.max()<1401655
        refs.append((start,ix))
    return refs

def read(clock,fold):
    if clock=='late':
        root=Path(os.environ['SCR'])/'joint'/DENSE
        receipt=json.loads(prior.verify(prior.ARCHIVE/LATE/'summary.json',PIN).read_text())
        assert not any(receipt[k]for k in ('fitted','sender','labels','old_proposals'))
        stamp=receipt['roles'][str(fold)]['dense']
    else:
        root=prior.ARCHIVE/prior.EARLY
        receipt=json.loads(prior.verify(root/'summary.json',prior.EARLY_DIGEST).read_text())
        assert receipt['labels']==0 and receipt['fresh_strings']
        stamp=receipt['blocks'][str(fold)]['packet']
    with np.load(prior.verify(root/f'{fold}.npz',stamp),allow_pickle=False)as f:
        q=f['q'];k=f['fold'];fp=f['fp'];target=f['eligible']
        assert (k==fold).all() and f['clear'].all() and tuple(f['names'].tolist())==HEADS
        logits=f['posterior']
    assert logits.shape==(len(q),2117,6)and np.isfinite(logits).all()
    v=expit(logits[:,:,:4].astype('f'))
    del logits
    prob=(v/v.sum(1,keepdims=True,dtype='d')).astype('f')
    assert np.all(prob>=0) and np.isfinite(prob).all()
    return q,np.ascontiguousarray(fp[:,0]),target,prob,stamp

def historical():
    training=Path(os.environ['WORK'])/'phase17/input'
    x=np.empty((1401655,256),'u1')
    for j,(key,sl) in enumerate([('measured.npy',slice(658360)),('broad.npy',slice(658360,None))]):
        x[sl]=np.load(prior.verify(training/key,prior.FP[j]),mmap_mode='r')[:,0]
    return x,prior.COUNTS[x].sum(1,dtype='i4')

def candidates(prob):
    n,t,_=prob.shape
    assert t==2117
    mask=np.zeros((n,t),bool)
    for j in range(4):
        ix=np.argsort(-prob[:,:,j],axis=1,kind='stable')[:,:32]
        mask[np.arange(n)[:,None],ix]=True
    return mask

def compare(q,where,history,refs,closest):
    x,xn=history
    qn=prior.COUNTS[q].sum(1,dtype='i4')
    i,t=[k.astype('i4')for k in np.nonzero(where)]
    sims=[]
    for start,ix in refs:
        hit=np.zeros((len(i),2),'i4')
        values=[q,x,qn,xn,i,t,start,ix,hit]
        assert all(v.flags.c_contiguous for v in values)
        closest(len(i),*[int(v.ctypes.data)for v in values])
        assert np.all(hit[:,0]>=0) and np.all(hit[:,1]>0)and np.all(hit[:,0]<=hit[:,1])
        z=np.zeros(where.shape,'f')
        z[i,t]=hit[:,0]/hit[:,1]
        sims.append(z)
    return sims

def decisions(axis,prob,where,a,w):
    n=len(prob)
    x=np.arange(n)[:,None]
    d,p,s,c=np.moveaxis(prob,2,0)
    def best(score):
        return np.argsort(-np.where(where,score,-np.inf),axis=1,kind='stable')[:,:10]
    def keep(score,j):
        v=score.copy()
        if j:
            v[x,old[:,:j]]=np.arange(j+2,2,-1)
        return v
    old=best(p);first=best(d)[:,:1]
    rise=np.clip((a-.4)/.3,0.,1.)
    lost=np.minimum(np.clip((w-.24)/.26,0.,1.),np.clip((w-a)/.15,0.,1.))
    fav=np.minimum(np.clip((a-.24)/.26,0.,1.),np.clip((a-w)/.15,0.,1.))
    local=rise*d+(1-rise)*p
    nearest=rise[x,first]
    risk=np.exp(-1.6*lost)
    offset=np.roll(rise,1,axis=1)
    adjusted=local*risk
    all_arms=dict(direct=d,protein=p,scrambled=s,consensus=c,half=(p+d)*.5,
        local=local,local_null=rise*d+(1-rise)*s,rotated=offset*d+(1-offset)*p,
        witness=a,leader=nearest*d+(1-nearest)*p,
        guarded=keep(adjusted,3),free=adjusted,first=keep(adjusted,1),seventh=keep(adjusted,7),
        no_gate=keep(p*risk,3),fixed_mix=keep(.5*(p+d)*risk,3),
        wrong_sign=keep(local*np.exp(-1.6*fav),3),prior=keep(local*np.exp(fav-lost),3),
        weak_only=keep(d*risk,3),strongest=local*np.exp(fav-lost),vote=(p+c)*.5,
        corroborated=keep(np.sqrt(local*c)*risk,3),local_vote=rise*d+(1-rise)*(.5*(p+c)))
    orders={name:axis[best(val)]for name,val in all_arms.items()}
    for key in ('guarded','first','seventh'):
        j={'guarded':3,'first':1,'seventh':7}[key]
        np.testing.assert_array_equal(orders[key][:,:j],orders['protein'][:,:j])
    assert all(z.shape==(n,10)and(np.diff(np.sort(z,1),1)>0).all()for z in orders.values())
    return orders

def main():
    import time
    begin=time.monotonic()
    dest=ROOT/os.environ['PBS_JOBID']
    dest.mkdir(exist_ok=False,parents=True)
    scan=prior.kernel();bank=historical()
    files={};axis=None;counts=[]
    for clock in ('late','early'):
        rows=0
        for k in range(4):
            q,fp,t,prob,stamp=read(clock,k)
            if axis is None:axis=t
            np.testing.assert_array_equal(t,axis)
            if not k:ref=references(clock,axis)
            mask=candidates(prob)
            a,w=compare(fp,mask,bank,ref,scan)
            ranks=decisions(axis,prob,mask,a,w)
            for ix in (np.array([0]),np.arange(17)[::-1]):
                small=candidates(prob[ix])
                a1,w1=compare(np.ascontiguousarray(fp[ix]),small,bank,ref,scan)
                np.testing.assert_array_equal(a[ix],a1);np.testing.assert_array_equal(w[ix],w1)
                control=decisions(axis,prob[ix],small,a1,w1)
                for name in ranks:np.testing.assert_array_equal(control[name],ranks[name][ix])
            key=clock+str(k);path=dest/(key+'.npz')
            with path.open('xb')as f:np.savez_compressed(f,ids=q,axis=t,**ranks)
            files[key]=dict(rows=len(q),forecast=prior.sha(path),input=stamp,opportunities=int(mask.sum()))
            rows+=len(q)
            print('ISSUED',key,len(q),mask.sum(),round(time.monotonic()-begin,2),flush=True)
            del prob,a,w
        counts.append(rows)
    assert counts==[18323,3518]
    (dest/'sealed.json').write_text(json.dumps(dict(scripts=code(),sources=files,arms=list(ranks),labels=False,counts=counts,
        singleton_and_reversed=8*18*10*len(ranks),fit=False),sort_keys=True))
    print('SEALED',prior.sha(dest/'sealed.json'))
if __name__=='__main__':main()
