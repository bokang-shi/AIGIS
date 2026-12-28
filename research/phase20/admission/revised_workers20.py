"""Sharded replay of the archived Independent operator, with no outcomes or new calibration."""
from types import SimpleNamespace as NS
from pathlib import Path
import os,sys,numpy as np
import revision_replay20 as upstream
from revision_replay20 import c,service,torch

SCOPE=('historical','prior')
SECTION=(0,2304,4581)
ROOT=upstream.HOME/'eligible'
SOURCE=('revision_replay20.py','revised_workers20.py','REVISED_CHECK.md')
def files():
    # admit20 lives in the immutable upstream service release. The three
    # new source hashes belong to this worker's own release.
    return {key:c.sha(Path(__file__).resolve().parent/key) for key in SOURCE}
def issue(slot,data):
    files()
    h,x,a=upstream.fetch(data,False)
    arm,lane=divmod(slot,2)
    assert SCOPE[arm]==h['policy'] and np.all(np.diff(x['q'])>0)
    model=service.Session(threads=c.THREADS)
    policy=h['policy']
    left,right=SECTION[lane:lane+2]
    select=np.arange(left,right)
    def study(idx,batch,block=()):
        before=x['order__registered_dominance'][idx]
        starter=dict(registered_dominance=before.copy())
        obj=NS(fp=x['fp'][idx],native=x['native'][idx],blocked=x['blocked'][idx].copy(),
                names=a['names'],x=a['x'][idx],
                components={'registered':(x['registered__entry'][idx],x['registered__utility'][idx])})
        obj.blocked[list(block)]=True
        out=model.predict(obj,starter,role=0,batch=batch)
        c.eq(starter['registered_dominance'],before);c.eq(out.initial,before)
        assert not out.use[obj.blocked].any()
        c.eq(out.reporting[:,:3],before[:,:3])
        for key in upstream.KEYS[:-1]:
            trial=getattr(out,key)
            assert trial.shape==before.shape and np.min(np.diff(np.sort(trial,axis=1),axis=1))>0
            c.eq(trial[~out.use],before[~out.use])
        return out
    first=study(select,32)
    loc=np.r_[np.linspace(len(select)-1,0,38,dtype=int),0,1,0,37,4]
    second=study(select[loc],7)
    solo=study(select[loc[:1]],1)
    guard=study(select[loc[:8]],3,(0,3,7))
    pick=[1,2,4,5,6]
    packet={'q':x['q'][select]}
    for key in upstream.KEYS:
        v=getattr(first,key)
        c.eq(v[loc],getattr(second,key));c.eq(v[loc[:1]],getattr(solo,key))
        c.eq(v[loc[pick]],getattr(guard,key)[pick])
        packet[key]=v
    path=ROOT/f'part{slot}.npz'
    raw=c.store(path,packet)
    signed=c.save(path.with_suffix('.json'),dict(policy=policy,slot=slot,source=data,
        package=upstream.PIN,files=files(),range=[left,right],output=raw,
        fields={n:c.sig(v)for n,v in packet.items()},chemistry=c.sig(x['fp'][select]),
        features=h['features'],mode=h['mode'],labels=False))
    c.log('REVISED ELIGIBLE',slot,signed,policy,len(packet['q']),int(first.use.sum()))
def collect(tokens):
    assert len(tokens)==4 and not (ROOT/'replay.json').exists()
    data=[];proof=[]
    for slot,digest in enumerate(tokens):
        path=ROOT/f'part{slot}.npz'
        h=c.note(path.with_suffix('.json'),digest)
        assert h['package']==upstream.PIN and not h['labels']
        assert h['files']==files() and h['policy']==SCOPE[slot//2] and h['slot']==slot
        z=c.read(c.pin(path,h['output']))
        assert h['fields']=={key:c.sig(v) for key,v in z.items()}
        if slot>=2:
            assert proof[slot-2]['chemistry']==h['chemistry']
            c.eq(data[slot-2]['q'],z['q'])
        data.append(z);proof.append(h)
    assert len(set(x['features']for x in proof))==1
    assert proof[0]['source']==proof[1]['source'] and proof[2]['source']==proof[3]['source']
    output=dict(q=np.r_[data[0]['q'],data[1]['q']])
    assert len(output['q'])==4581 and 15874 not in output['q'] and np.all(np.diff(output['q'])>0)
    for j,tag in enumerate(SCOPE):
        for key in upstream.KEYS:
            output[tag+'__'+key]=np.concatenate([f[key]for f in data[2*j:2*j+2]])
    pack=c.store(ROOT/'replay.npz',output)
    stamp=c.save(ROOT/'replay.json',dict(parts=tokens,inputs=[proof[0]['source'],proof[2]['source']],
           output=pack,labels=False,files=files(),operator=upstream.PIN,
           fields={t:c.sig(v)for t,v in output.items()}))
    c.log('REVISED ELIGIBLE COMPLETE',stamp,pack)
if __name__=='__main__':
    if sys.argv[1]=='seal':collect(sys.argv[2:])
    else:
        slot=int(os.environ['SLOT'])-1
        assert len(sys.argv)==9 and slot in range(4)
        start=1+4*(slot//2)
        torch.set_num_threads(c.THREADS);torch.set_num_interop_threads(1)
        with c.threadpool_limits(limits=1,user_api='blas'):
            issue(slot,sys.argv[start:start+4])
