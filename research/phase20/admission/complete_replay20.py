"""Numerical consequence of acquisition F under a pre-existing adapter. No refitting."""
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import os,sys
import revision_replay20 as api
from revision_replay20 import c,torch,service

OP=api.PIN
SOURCE=('complete_replay20.py','revision_replay20.py','COMPLETE_CHECK.md')
E_REPLAY='676e3f936b33d5cc9305f32a255e61c84d91b09dda1d30c6b1778216b72447df'
POP='8d544bc18d5ad46274454233c8b3e0fd5c9937120e7bee38324dd8c70d951a6f'
ALGORITHM='792752ce1ab6d2260894fa3d5ee50f635e7e9004d55060f16e303d6705cda2cf'
ASSEMBLER='73b3152268c7c596a02cc753a196d193dbbfb42edf154c4e1f5ed08bedcefa94'
BINS=(0,1152,2304,3456,4581)
HOME=api.HOME/'complete'
PREVIOUS=api.HOME/'eligible'
def files():
    return {name:c.sha(Path(__file__).resolve().parent/name)for name in SOURCE}
def evidence():
    card=c.note(PREVIOUS/'replay.json',E_REPLAY)
    assert card['operator']==OP and not card['labels']
    z=c.read(c.pin(PREVIOUS/'replay.npz',card['output']))
    assert card['fields']=={key:c.sig(value)for key,value in z.items()}
    return z,card
def inputs(args):
    old,card=evidence()
    history,original,prior=api.fetch(card['inputs'][0],False)
    h,x,a=api.fetch(args,False)
    if h['settings']['finite_library']!=POP or h['settings']['algorithm']!=ALGORITHM or h['code']!=ASSEMBLER:
        raise ValueError('acquisition F identity')
    if h['policy']!='historical'or h['acquisition']!='complete'or not (
        h['omitted_role']==0 and h['excluded']==15874 and h['rows']==4581 and h['activity_labels']==0):
        raise ValueError('acquisition clock')
    for u in (h,history):
        assert u['mode']=='grouped-technical-only'and not u['eligible_for_scored_development']and not u['limited']
    c.eq(x['q'],old['q'])
    for k in ('q','native','fp','blocked'):c.eq(x[k],original[k])
    for k in ('q','native','x','names'):c.eq(a[k],prior[k])
    c.eq(original['order__registered_dominance'],old['historical__initial'])
    return x,a
def issue(slot,args):
    if slot not in range(4)or len(args)!=4:raise ValueError('four subroles')
    target=HOME/f'shard{slot}.json'
    if target.exists():raise FileExistsError('duplicate result')
    x,feat=inputs(args)
    start,stop=BINS[slot:slot+2];ids=np.arange(start,stop)
    model=service.Session(threads=c.THREADS)
    def select(idx,batch,lock=()):
        active=x['order__registered_dominance'][idx]
        starter=dict(registered_dominance=active.copy())
        packet=NS(fp=x['fp'][idx],native=x['native'][idx],blocked=x['blocked'][idx].copy(),
             names=feat['names'],x=feat['x'][idx],
             components={'registered':(x['registered__entry'][idx],x['registered__utility'][idx])})
        if lock:packet.blocked[list(lock)]=True
        r=model.predict(packet,starter,role=0,batch=batch)
        c.eq(starter['registered_dominance'],active);c.eq(r.initial,active)
        assert not r.use[packet.blocked].any()
        c.eq(r.reporting[:,:3],active[:,:3])
        for key in api.KEYS[:-1]:
            a=getattr(r,key)
            if np.any(np.diff(np.sort(a,axis=1),axis=1)<=0):raise ValueError('duplicate')
            c.eq(a[~r.use],active[~r.use])
        return r
    result=select(ids,32)
    local=np.r_[np.linspace(len(ids)-1,0,29,dtype=int),7,0,7,17]
    alt=select(ids[local],7);one=select(ids[local[:1]],1)
    block=select(ids[local[:8]],3,(0,3,7))
    payload=dict(q=x['q'][ids])
    for k in api.KEYS:
        v=getattr(result,k);payload[k]=v
        c.eq(v[local],getattr(alt,k));c.eq(v[local[:1]],getattr(one,k))
        good=[1,2,4,5,6]
        c.eq(v[local[good]],getattr(block,k)[good])
    sealed=c.store(target.with_suffix('.npz'),payload)
    stamp=c.save(target,dict(source=files(),features=args,operator=OP,base=E_REPLAY,slot=slot,
          rows=[start,stop],entry=c.sig(x['registered__entry'][ids]),utility=c.sig(x['registered__utility'][ids]),
          output=sealed,fields={n:c.sig(v)for n,v in payload.items()},assessment=False))
    c.log('COMPLETE ACQUISITION',slot,stamp,int(result.use.sum()))
def join(tokens):
    path=HOME/'replay.json'
    if len(tokens)!=4 or path.exists():raise ValueError('unfinished or duplicate')
    previous,record=evidence()
    checks=[];parts=[]
    for slot,token in enumerate(tokens):
        p=HOME/f'shard{slot}.json'
        h=c.note(p,token)
        if h['slot']!=slot or h['operator']!=OP or h['base']!=E_REPLAY or h['source']!=files()or h['assessment']:
            raise ValueError('wrong capsule')
        z=c.read(c.pin(p.with_suffix('.npz'),h['output']))
        assert h['fields']=={k:c.sig(v)for k,v in z.items()}
        c.eq(previous['q'][slice(*h['rows'])],z['q'])
        parts.append(z);checks.append(h['features'])
    assert all(row==checks[0]for row in checks)
    d={k:np.concatenate([z[k]for z in parts])for k in parts[0]}
    c.eq(d['q'],previous['q']);c.eq(d['use'],previous['historical__use'])
    changed={}
    for k in api.KEYS[:-1]:
        a=d[k];b=previous['historical__'+k]
        changed[k]=dict(positions=np.sum(a!=b),lists=np.sum(np.any(a!=b,axis=1)),
            memberships=np.sum(np.any(np.sort(a,1)!=np.sort(b,1),axis=1)),leaders=np.sum(a[:,0]!=b[:,0]))
    key=c.store(path.with_suffix('.npz'),d)
    seal=c.save(path,dict(files=files(),inventory=checks[0],base=E_REPLAY,operator=OP,assessment=False,
            parts=tokens,output=key,fields={k:c.sig(v)for k,v in d.items()},drift=changed))
    c.log('CAPTURE COMPLETE',seal,key,changed)
if __name__=='__main__':
    with c.threadpool_limits(limits=1,user_api='blas'):
        if sys.argv[1]=='join':join(sys.argv[2:])
        else:
            torch.set_num_threads(c.THREADS);torch.set_num_interop_threads(1)
            issue(int(os.environ['SLOT'])-1,sys.argv[1:])

