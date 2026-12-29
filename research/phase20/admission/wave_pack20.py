"""Verify every raw prediction and retain sufficient opportunities for on-demand replay."""
from pathlib import Path
import re,sys,numpy as np
import admit20 as c
import wave_fit20 as f
import arc_pack20 as ap
ROOT=c.STORE/'wave_fit_A'
SOURCE=f.SCRIPT+('arc_pack20.py','wave_pack20.py','wave_order20.py','arc_policy20.py')
def graph(raw):
    assert raw.shape[-1]==len(f.SCHEMA)
    r=raw.astype('f')
    l=-np.logaddexp(0.,-r[...,11])-np.logaddexp(0.,-r[...,12])
    joined=l-np.log(-np.expm1(np.minimum(-1.e-7,l)))
    return np.concatenate((r,joined[...,None]),axis=2)
def pack(label,job,pin,parent):
    assert re.fullmatch('a[A-Za-z0-9]+',label)
    assert re.fullmatch(r'\d+\.pbs-\d+',job)
    root=c.XX/'logs/slots'/label/job
    h=c.note(root/'run.json',pin)
    assert h['job']==job and len(h['shards'])==4
    m=ap.merit()
    lookup=np.full(c.T,-1,'i2');lookup[m['eligible']]=np.arange(c.S)
    current=lookup[m['incumbent']]
    assert (current>=0).all()
    whole=np.zeros(len(current),bool)
    store=[];holds=[]
    for k,s in enumerate(h['shards']):
        assert s['slot']==k+1 and s['returncode']==0
        text=c.pin(root/(str(k+1)+'.log'),s['sha256']).read_text()
        a,b=re.findall('WAVE COMMITTED '+str(k)+' ([a-f0-9]{64}) ([a-f0-9]{64})',text)[0]
        t=ROOT/f'fold{k}.json'
        rec=c.note(t,a);st=rec['setup']
        assert rec['packet']==b and st['script']==c.code(f.SCRIPT) and st['source']==parent
        assert st['role']==k and not st['native_slate'] and not st['probe'] and st['labels_held']==0
        assert st['models']==list(f.SCHEMA)
        for key,info in rec['models'].items():c.pin(f.weights(k)/(key+'.txt'),info['model'])
        z=c.read(c.pin(t.with_suffix('.npz'),b))
        c.eq(z['eligible'],m['eligible']);c.eq(z['names'],list(f.SCHEMA))
        assert c.sig(z['q'])==rec['roster']
        loc=np.searchsorted(m['q'],z['q'])
        assert len(loc)==len(np.unique(loc)) and not whole[loc].any()
        c.eq(m['q'][loc],z['q'])
        whole[loc]=True;holds.append(a)
        for i in range(0,len(loc),96):
            r=loc[i:i+96]
            raw=graph(z['raw'][i:i+96])
            top=np.argsort(-raw,axis=1,kind='stable')[:,:14,:]
            reach=np.zeros((len(r),c.S),bool)
            t=np.arange(len(r))[:,None]
            reach[t,top.reshape(len(r),-1)]=True
            reach[t,current[r]]=False
            cap=int(reach.sum(axis=1).max())
            rr,tt=np.nonzero(reach)
            out=np.full((len(r),10+cap),-1,'i2')
            out[:,:10]=current[r]
            off=np.r_[0,np.cumsum(reach.sum(axis=1))]
            out[rr,10+np.arange(len(tt))-off[rr]]=tt
            valid=out>=0
            rank=raw[t,out.clip(0)]
            rank[~valid]=-np.inf
            # Full ranking tie breaks are determined by the compact id.
            ix=np.lexsort((np.broadcast_to(out[:,:,None],rank.shape),-rank),axis=1)
            c.eq(top,out[t[:,:,None],ix[:,:14]])
            rank[~valid]=0.
            store.append((r,out,rank.astype('f')))
        c.log('VERIFIED',k,len(loc))
    assert whole.all()
    width=max(v.shape[1]for _,v,_ in store)
    ids=np.full((len(current),width),-1,'i2')
    score=np.zeros((len(current),width,len(f.SCHEMA)+1),'f')
    for r,u,v in store:
        ids[r,:u.shape[1]]=u;score[r,:v.shape[1]]=v
    c.eq(ids[:,:10],current)
    packet=c.store(ROOT/'slim.npz',dict(q=m['q'],eligible=m['eligible'],ids=ids,prob=score))
    receipt=c.save(ROOT/'slim.json',dict(source=c.code(SOURCE),parent=parent,issue=holds,team=pin,
                names=list(f.SCHEMA)+['joined'],scores=packet,registration=ap.MERIT,labels_opened=False))
    c.log('WAVE COMPACT',receipt,packet,width,(ROOT/'slim.npz').stat().st_size)
if __name__=='__main__':pack(*sys.argv[1:])
