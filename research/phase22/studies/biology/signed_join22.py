"""Transport full-catalogue messages conditional on the predicted assay sign."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,time
import numpy as np
from scipy.special import expit
from join22 import route,source,KEYS,LAYOUTS,OUT,THREADS,peer
from io22 import load,save,signed,note,log,sha
from signal22 import LABELS,SCHEDULE,MODELS
import dominance22 as combine
PLAN=Path(__file__).with_name('CONDITIONAL.md')
PINS=['26cadfaf69dc8cc7adf476fea22fde1ba8807e7eccb38983eeb953eb4c9b746e',
    'e14315055c847cc498bda9a38d7e38fefc6b5e5d62db8b9c4c0720c954b9d173',
    'af7741d5c2bbb0e197d211fad653ab4d8ce8e4d738ce09bc22d593cdddca5655',
    '4f2faea06546fd999cec7be2d44d407d251eb71933fcd525094888fdbaa2ac04']
PREVIOUS='52ed14741f88f31e9054f99da0efbbbdfef8d470a08795a4949130166ae00f5e'
INDICES=[0,1,2,3,4,5,6,7,8,27,28,36,37,39,49]
CONTROL={1:2,5:6,7:8,27:28,36:37,39:49}
PROFILES=['active','logit','exposure_0.1','exposure_0.32','expected_yield']
def graph(i):
    if i==0:return 'chem'
    if i in CONTROL.values():return 'reassign'
    return 'protein'
def key(i,g,receiver,sender):return '__'.join((KEYS[i],g,receiver,sender))
def issue(i,k):
    rec=source(i)
    data=load(OUT/rec['unit']/'issued.npz',rec['scores'])
    mask=data['fold']==k
    q,axis=data['q'][mask],data['eligible']
    assert len(axis)==2117 and (q!=15874).all()
    tag=f'bS{i:02d}';root=OUT/tag;pin=sha(root/'verified.json')
    doc=signed(root/'verified.json',pin)
    cfg=doc['setup']
    assert not doc['labels'] and cfg['source']==rec and cfg['plan']==sha(SCHEDULE)
    assert cfg['code']==sha(Path(__file__).with_name('signal22.py')) and cfg['graph']==KEYS[i]
    b=root/f'fold{k}.json';r=signed(b,doc['roles'][str(k)])
    assert not r['labels'] and r['role']==k and r['setup']==cfg
    pack=load(b.with_suffix('.npz'),r['packet'])
    np.testing.assert_array_equal(q,pack['q'])
    np.testing.assert_array_equal(axis,pack['axis'])
    assert tuple(pack['methods'])==LABELS
    for name in LABELS:
        assert sha(MODELS/tag/f'fold{k}'/(name+'.txt'))==r['models'][name]['hash']
    raw=data['raw'][mask].astype('f')
    combine.N,combine.T=raw.shape
    combine.CACHE={i:np.concatenate((raw[None],pack['scores'].transpose(2,0,1).astype('f')))}
    c=combine.combine({i:1.})
    combine.CACHE={}
    def projection(u,raw=False,linear=False):
        order=np.argsort(-u,axis=1,kind='stable')[:,:112]
        v=np.take_along_axis(u,order,1).astype('d')
        v=expit(v) if raw else np.logaddexp(0.,25.*v) if linear else np.exp(v-v[:,:1])
        out=np.zeros(u.shape,'f')
        out[np.arange(len(u))[:,None],order]=(v/v.sum(1,keepdims=True)).astype('f')
        assert np.isfinite(out).all()
        return out,axis[order[:,:10]].astype('i2')
    models={'active':projection(raw,True)}
    for name,u in combine.utility(c):
        if name in PROFILES:models[name]=projection(u,linear=(name=="expected_yield"))
    assert set(models)==set(PROFILES)
    # A predicted negative sign has to be accompanied by evidence of reporting.
    risk=np.clip((1.-c.s)*np.sqrt(c.observed)*1.4,0,.92).astype('f')
    assert risk.shape==raw.shape and np.isfinite(risk).all()
    return q,axis,models,risk,dict(forecast=pin,fold=doc['roles'][str(k)],molecule=rec['receipt'])
def programme(i):
    chosen=graph(i)
    normal=[(x,x)for x in PROFILES]
    cross=[('active','logit'),('logit','active'),('active','exposure_0.32'),('exposure_0.32','active')]
    yield chosen,normal+cross+[('veto','active'),('veto','logit')]
    yield chosen+'_safe',normal
    if chosen!='chem':yield 'chem',[('active','active'),('logit','logit')]
    if i in (0,1,5,7,36,39):yield 'both',normal
def run(k,unit):
    start=time.monotonic();dst=OUT/unit/str(k);dst.mkdir(parents=True,exist_ok=True)
    t=peer.transport()
    root=OUT/'bCurrentA'/str(k)
    ref=signed(root/'verified.json',PINS[k]);assert not ref['labels'] and ref['role']==k
    earlier=OUT/'bJReadB';seal=signed(earlier/'verified.json',PREVIOUS)
    records=signed(earlier/'issued.json',seal['issued'])['receipts']
    independent={};cache={};proof={}
    for i in INDICES:
        q,a,m,r,part=issue(i,k)
        if cache:
            np.testing.assert_array_equal(q,case)
            np.testing.assert_array_equal(a,axis)
        else:case=q;axis=a
        proof[KEYS[i]]=part
        cache[i]=(m,r)
        for u,(_,y)in m.items():independent[key(i,'ind',u,u)]=y
        log('AVAILABLE',k,i,round(time.monotonic()-start,2))
    assert len(independent)==len(INDICES)*len(PROFILES)
    for layout in LAYOUTS:
        p=dst/(layout+'.json')
        if p.exists():
            r=signed(p,sha(p))
            assert r['worker']==sha(__file__)and r['molecular']==proof and r['contacts']==PINS[k]
            assert r['orders']==sha(p.with_suffix('.npz'))
            continue
        d=load(root/(layout+'.npz'),ref['held'][layout]['packet'])
        np.testing.assert_array_equal(d['q'],case)
        graphs={}
        for g in sorted({g for i in INDICES for g,_ in programme(i)}):
            h=route(d,t,g);graphs[g]=(h,t.route(h,h))
        def apply(i):
            methods,risk=cache[i];result={}
            for g,pairs in programme(i):
                h,j=graphs[g]
                for speaker in sorted({b for a,b in pairs}):
                    z=t.advance(methods[speaker][0],h,j)
                    for receiver,sender in pairs:
                        if sender!=speaker:continue
                        y=z
                        if receiver=='veto':
                            x,ranks=methods['active']
                            y=z*(1.-risk)
                            # Negative evidence suppresses a message, restoring the lost mass to the recipient.
                            gap=(z-y).sum(1)
                            y+=gap[:,None]*x
                        else:x,ranks=methods[receiver]
                        top=peer.top(t.mix(x,h.trust,y),axis)
                        top[h.trust==0]=ranks[h.trust==0]
                        result[key(i,g,receiver,sender)]=top
            return result
        orders=dict(independent)
        with ThreadPoolExecutor(max_workers=min(5,THREADS))as pool:
            for out in pool.map(apply,INDICES):orders.update(out)
        prev=OUT/'bJoinB'/str(k)/(layout+'.json')
        meta=signed(prev,records[f'{layout}_{k}'])
        assert meta['contacts']==PINS[k] and meta['scope']==layout and not meta['labels']
        old=load(prev.with_suffix('.npz'),meta['orders'])
        for i in INDICES[:9]:
            name=KEYS[i]
            np.testing.assert_array_equal(orders[key(i,'ind','active','active')],old[name])
            for g in set([graph(i),'chem']):
                np.testing.assert_array_equal(orders[key(i,g,'active','active')],old['__'.join((name,g,name))])
        assert all(y.shape==(len(case),10)and np.all(np.diff(np.sort(y,1),axis=1)>0)for y in orders.values())
        stamp=save(p.with_suffix('.npz'),q=case,axis=axis,owner=d['owner'],bucket=d['bucket'],**orders)
        card=note(p,dict(molecular=proof,contacts=PINS[k],scope=layout,role=k,worker=sha(__file__),
            plan=sha(PLAN),labels=False,orders=stamp,policies=list(orders),n=len(case),verified_previous=PREVIOUS))
        log('SEALED',k,layout,len(orders),card,round(time.monotonic()-start,2))
if __name__=='__main__':run(int(os.environ['SLOT'])-1,*sys.argv[1:])
