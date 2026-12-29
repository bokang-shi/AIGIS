"""Check incremental engineering parity with upstream raw held requests.

No classification, in-sample comparison, scoring or labels. The archive path
provides original chemistry, the 72-way slate and its 204 input features.
"""
import os,sys
from pathlib import Path
import numpy as np
import torch
import admit20 as c
import wave_live20 as wave
import expert_live20 as e
import duel_live20 as d

RAW='607d3274cdb98853a4e2865671970fa5c9911e2b69e1556cea68eaa7c79e4903'
FEATURES='91e00fcf7d4dda3872ea85063fa2ba8b8d1d428985ffaef65030dd95de35e051'
SOURCE=c.XX/'results/native/nStackB/4b0167a1378ab854/342716.pbs-8'
GALLERY='ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311'
def inputs():
    roster=c.read(c.pin(SOURCE/'issued.npz',RAW),'q','smiles','native','fp','blocked',
              'registered__entry','registered__utility','order__registered_dominance')
    view=c.read(c.pin(SOURCE/'features.npz',FEATURES),'q','names','native','x')
    c.eq(roster['q'],view['q']);c.eq(roster['native'],view['native'])
    roster['x']=view['x']
    assert len(roster['q'])==326 and len(view['names'])==204
    return roster,view['names']
def exercise(roster,names,run,arm,rows,mode,trial):
    source=roster['order__registered_dominance']
    def call(subset,veto=None,batch=24):
        y={k:u[subset]for k,u in roster.items()}
        mask=~y['blocked']
        if veto is not None:mask[veto]=False
        shared=dict(fp=y['fp'],clear=mask,native=y['native'],x=y['x'],names=names,
                    current=source[subset],role=mode,batch=batch)
        if arm=='expert':
            return run.predict(entry=y['registered__entry'],utility=y['registered__utility'],**shared)
        return run.predict(smiles=y['smiles'],**shared)
    response=call(rows)
    used=rows[response.use]
    if len(used)<12:raise ValueError('Insufficient eligible cases')
    probe=np.array([2,11,0,2,9,8,17]) if len(used)>17 else np.array([2,11,0,2,9,8,7])
    ix=used[probe]
    inverse=np.flatnonzero(response.use)[probe]
    twin=call(ix,batch=3)
    c.eq(twin.order,response.order[inverse]);assert twin.use.all()
    only=call(ix[:1]);c.eq(only.order,twin.order[:1])
    veto=call(ix,veto=[0,1,3])
    c.eq(veto.use,[False,False,True,False,True,True,True])
    c.eq(veto.order[~veto.use],source[ix[~veto.use]])
    c.eq(veto.order[veto.use],twin.order[veto.use])
    old=source[rows]
    values=response.order
    c.eq(old[~response.use],values[~response.use])
    assert np.min(np.diff(np.sort(values,axis=1),axis=1))>0
    note=dict(rows=len(rows),digests=c.sig(values),used=len(used),repeated=len(ix),vetoes=3,
           changed=int(np.any(values!=old,axis=1).sum()),first=int(np.sum(values[:,0]!=old[:,0])),
           membership=int(np.any(np.sort(values,axis=1)!=np.sort(old,axis=1),axis=1).sum()))
    c.log('AUTHENTICATED ADAPTER',arm,mode,note)
    return note,values
def run(stamps,trial):
    assert c.REMOTE
    docs={'expert':stamps[0],'duel':stamps[1]}
    home=c.XX/'workstation/admission'
    roster,names=inputs()
    gallery=wave.Gallery(GALLERY,threads=c.THREADS)
    rows=np.arange(len(roster['fp']))[::12 if trial else 1]
    ss=roster['q'][rows]
    values={'q':ss,'current':roster['order__registered_dominance'][rows]}
    reports={}
    for arm,h in docs.items():
        if h=='skip':continue
        if arm=='expert':
            app=e.Expert(gallery,home/'expert_A/trained',h)
        else:
            encoders=d.Encoders(c.HERE.parent/'independent',c.LOCAL/'geometry_memory')
            app=d.Challenger(gallery,home/'duel_A/all',h,encoders)
        for mode in ('mean',0):
            note,a=exercise(roster,names,app,arm,rows,mode,trial)
            name=arm+'_'+str(mode)
            values[name]=a
            reports[name]=note
    assert reports
    loc=c.STORE/'neural_service'/('trial' if trial else 'full')/os.environ['PBS_JOBID']
    key=c.store(loc/'order.npz',values)
    stamp=c.save(loc/'parity.json',dict(source=c.sha(__file__),ordered=key,trial=trial,labels=False,
          signatures=docs,raw=RAW,features=FEATURES,gallery=GALLERY,receipts=reports))
    c.log('SERVICE CHECKED',stamp,key)
if __name__=='__main__':
    torch.set_num_threads(c.THREADS);torch.set_num_interop_threads(1)
    assert sys.argv[1]in ('trial','full')
    run(sys.argv[2:],sys.argv[1]=='trial')

