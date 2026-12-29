"""Bind fitted contacts to the current peer layouts, including the restored owner."""
from pathlib import Path
import sys,os,time,json
import numpy as np
import lightgbm as lgb
from types import SimpleNamespace as Record
from refit_contact22 import c,PLAN,OUT,MODEL,PINS
from io22 import sha,note,save,provenance,load,signed,log
import live22
import crossed22 as h
AUTH='3a97537ae2fb9b3d1ba800f0457fe0e5ce4368e6b15396dc73cd210513a68173'
def authority(mode,k,prior):
    d=h.BASE/'jCrossB';name=f'{k}_{mode}'
    x=signed(d/(name+'.json'),prior['omissions'][mode][k])
    assert not x['labels'] and not any(x['control_differences'].values())
    m=signed(d/'contacts'/(name+'.json'),x['weights'])
    assert not m['labels'] and m['parent']==PINS[k] and m['engine']==live22.ENGINE
    return load(d/'contacts'/(name+'.npz'),m['packet']),m['packet']
def stage(k,name):
    root=OUT/'bEdgesA'/str(k);dst=OUT/name/str(k)
    dst.mkdir(exist_ok=True,parents=True)
    assert not (dst/'verified.json').exists()
    h0=sha(root/'verified.json');rec=signed(root/'verified.json',h0)
    assert rec['role']==k and rec['source']==PINS[k] and not rec['labels']
    assert rec['plan']==sha(PLAN) and rec['code']==sha(Path(__file__).with_name('refit_contact22.py'))
    parent=signed(h.BASE/'jReadB/summary.json',AUTH)
    s=live22.stage()
    z,head,post,proof=s.previous.previous.source('late',k)
    assert z.clear.all()
    peers=s.api.peers
    trained={}
    for n,m in rec['trained'].items():
        if n=='chem':
            f=h.HOME/'models/joint/jContactA'/str(k)/'chem24.txt'
        else:f=MODEL/'bEdgesA'/str(k)/(n+'.txt')
        assert sha(f)==m['weight']
        trained[n]=lgb.Booster(model_file=str(f)),m['columns']
    held={}
    for mode in c.LAYOUTS:
        current,pin=authority(mode,k,parent)
        np.testing.assert_array_equal(z.q,current['q'])
        old=load(root/(mode+'.npz'),rec['held'][mode]['packet'])
        t='whole' if mode=='official'else mode
        parts=s.schedule.allocate(t,z.fp,z.raw,z.neutral,z.clear)
        pieces=[]
        for group,n in enumerate(parts.sizes):
            r=np.flatnonzero(parts.bucket==group)
            d=Record(fp=z.fp[r],raw=z.raw[r],neutral=z.neutral[r],axis=z.eligible,role=k,
                  head={name:y[r]for name,y in head.items()},names=post.names,posterior=post.posterior[r],
                  use=z.clear[r],positions=np.arange(len(r)))
            u=peers.controls.direct(d.head,d.names,d.posterior)
            with s.relay.relay.paired.forecasts.geometry(len(r),compiled=t=='whole')as (find,gram):
                context=peers.controls.links.graph(d.fp,d.raw,d.neutral,peers.controls.propose(u['assigned']),
                                                  find=find,gram=gram)
            assert len(context.g.reference)==n
            e=peers.descriptors.features(d.fp,u,context)
            mask=e.rank<24
            v=dict(left=r[e.left[mask]],right=r[e.right[mask]],rank=e.rank[mask],tanimoto=e.traits[mask,7])
            for arm,(model,cols)in trained.items():
                data=np.ascontiguousarray(e.traits[mask][:,cols],dtype='f')
                v[arm]=model.predict(data,num_threads=1).astype('f')
            pieces.append(v)
        values={key:np.concatenate([v[key]for v in pieces]) for key in pieces[0]}
        values.update(q=z.q,bucket=parts.bucket,owner=parts.owner)
        i=current['rank']<24
        for a in ('q','bucket','owner'):np.testing.assert_array_equal(values[a],current[a])
        for a in ('left','right','rank'):np.testing.assert_array_equal(values[a],current[a][i])
        np.testing.assert_array_equal(values['chem'],current['chem24'][i])
        np.testing.assert_array_equal(values['tanimoto'],current['direct'][i,7])
        assert set(values)==set(old)
        changed=[a for a in values if not np.array_equal(values[a],old[a])]
        missed=np.setdiff1d(z.q,old['q']);removed=np.setdiff1d(old['q'],z.q)
        packet=save(dst/(mode+'.npz'),**values)
        held[mode]=dict(packet=packet,authority=pin,changed=changed,rows=len(z.q),previous=len(old['q']),
            gained=len(missed),lost=len(removed),edges=len(values['left']),strict_replay=True)
        log('ALIGNED',k,mode,len(z.q),len(old['q']),changed)
    rec.update(held=held,job=os.environ['PBS_JOBID'],revalidated=h0,alignment=sha(__file__),reference=AUTH)
    stamp=note(dst/'verified.json',rec)
    log('CLOSED',k,stamp)
if __name__=='__main__':stage(int(os.environ['SLOT'])-1,sys.argv[1])
