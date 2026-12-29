"""Preserve independent top sets and all incumbent-native competitors for diagnostics."""
import os,sys,re
import numpy as np
import admit20 as c
import arc20 as arc
def receive(label,job,stamp):
    assert re.fullmatch('a[A-Za-z0-9]+',label)
    assert re.fullmatch(r'\d+\.pbs-\d+',job)
    root=c.XX/'logs'/'slots'/label/job
    f=c.note(root/'run.json',stamp)
    assert f['job']==job and len(f['shards'])==4
    for k,r in enumerate(f['shards']):
        u=k+1
        assert r['slot']==u and r['returncode']==0
        text=c.pin(root/(str(k+1)+'.log'),r['sha256']).read_text()
        a,b=re.findall('ARC COMMITTED '+str(k)+' ([a-f0-9]{64}) ([a-f0-9]{64})',text)[0]
        j=arc.fitdir()/f'fold{k}.json'
        rec=c.note(j,a)
        assert rec['setup']['outer']==k and not rec['setup']['probe']
        assert not rec['labels_opened']and rec['setup']['held_labels']==0
        assert rec['setup']['arm']==list(arc.ARMS) and rec['predictions']==b
        assert rec['setup']['scripts']==c.code(arc.NAMES)
        for key,h in rec['models'].items():c.pin(arc.modeldir(k)/(key+'.txt'),h['digest'])
        data=c.read(c.pin(j.with_suffix('.npz'),b))
        assert c.sig(data['q'])==rec['rows']
        c.eq(data['roles'],list(arc.ARMS))
        yield k,data,rec
def score(p):
    # Record and sign odds factorised according to the two binary objectives.
    r=p[...,8];s=p[...,9]
    a=-np.logaddexp(0.,-r)-np.logaddexp(0.,-s)
    z=a-np.log(-np.expm1(np.minimum(-1e-7,a)))
    return np.concatenate((p,z[...,None]),axis=-1)

MERIT='a2ca50b115be2ae85f9f1192a1c6c6dcadf73931cb03bb77c5b412db37b5bb51'
AREA=c.STORE/'arc_A'
def merit():
    p=(c.XX/'workstation/admission'if c.REMOTE else c.STORE)/'merit_A'
    rec=c.note(p/'registered.json',MERIT)
    assert rec['forecast_only'] and rec['source']==c.LIVE
    v=c.read(c.pin(p/'registered.npz',rec['scores']))
    assert {k:c.sig(a)for k,a in v.items()}==rec['fields']
    c.eq(v['incumbent'],c.anchor()[c.SCORE_KEYS[0]][v['q']])
    return v
def slim(raw,native,current,eligible):
    assert raw.dtype==np.float16 and raw.shape[1:]==(c.S,len(arc.ARMS))
    assert native.shape==(len(raw),72) and current.shape==(len(raw),10)
    lookup=np.full(c.T+1,-1,'i2')
    lookup[eligible]=np.arange(c.S)
    assert (lookup[current]>=0).all()and np.all((native<0)==(lookup[native]<0))
    nrow=np.arange(len(raw))[:,None]
    y=score(raw.astype('f'))
    leaders=np.argsort(-y,axis=1,kind='stable')[:,:20].astype('i2')
    # Rows 0..9 correspond to supplied answers including any not in the native slate.
    # Rows 10..81 preserve exactly the provided slate. Remaining rows are independent
    # sorted projections for each learned curve. No voter from another query enters.
    ids=np.column_stack([lookup[current],lookup[native],leaders.reshape(len(raw),-1)])
    prob=raw[nrow,ids.clip(0)]
    prob[ids<0]=0
    assert np.isfinite(prob).all()
    return ids,prob
def pack(args):
    label,job,digest=args
    m=merit()
    kname='compact'
    c.log('ARC MERIT',c.sig(m['ids']),m['ids'].shape)
    n=len(m['q']);w=82+20*(len(arc.ARMS)+1)
    ids=np.full((n,w),-1,'i2')
    prob=np.empty((n,w,len(arc.ARMS)),'f2')
    checked=np.zeros(n,bool)
    info=[]
    for k,v,rec in receive(label,job,digest):
        ix=np.searchsorted(m['q'],v['q'])
        c.eq(m['q'][ix],v['q']);c.eq(m['eligible'],v['eligible'])
        assert np.unique(ix).size==len(ix) and not checked[ix].any()
        checked[ix]=True
        for start in range(0,len(ix),80):
            sl=slice(start,start+80)
            jj=ix[sl]
            def row(p):return slim(v['raw'][p],m['ids'][ix[p]],m['incumbent'][ix[p]],m['eligible'])
            out=row(sl)
            ids[jj]=out[0];prob[jj]=out[1]
            if not start:
                for adr in ([2,0,2,1],[3]):
                    alt=row(adr)
                    c.eq(alt[0],out[0][adr]);c.eq(alt[1],out[1][adr])
        info.append(dict(role=k,raw=rec['predictions'],rows=rec['rows'],calibration=rec['setup']['source']))
        c.log('PACKED',k,len(ix),c.sig(ids[ix]))
    assert checked.all()
    c.eq(m['incumbent'],m['eligible'][ids[:,:10]])
    p=c.store(AREA/(kname+'.npz'),dict(q=m['q'],ids=ids,eligible=m['eligible'],prob=prob))
    z=c.save(AREA/(kname+'.json'),dict(registration=MERIT,source=c.code((*arc.NAMES,'arc_pack20.py')),
                       arms=list(arc.ARMS),job=job,label=label,parent=digest,claims=info,
                       active=c.sig(m['incumbent']),values=p,labels_opened=False))
    c.log('APPLICATION SEALED',z,p,(AREA/(kname+'.npz')).stat().st_size)
if __name__=='__main__':pack(sys.argv[1:])
