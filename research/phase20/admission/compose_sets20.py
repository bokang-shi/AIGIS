"""Post-hoc transfer across independent decisions on the Original development panel."""
import numpy as np
from types import SimpleNamespace as NS
import sys
import admit20 as c
import expert_orders20 as placement
from expert_read20 import BASE,MERIT,U
GP='2566920506b3bff0fb85620e9a09b64a30830d464e67016b1a47ae99c3275aa2'
NETWORK='6ba10b4f6e23ce44aad6a732262e1da018b2a3d1dba1a731b4dee16701e0aa5d'
REFERENCE='c5cd076be39a37f1357d8aba689489781ae577224687744670f13559505c4e4c'
ROOT=c.STORE/'compose_set_A'
LAYERS=dict(unchanged=None,corroborated='support_aligned_condition',false_agreement='support_agreement_false',
            shrunk='shrink_signed',signed='support_aligned_signed')
POLICIES=('probability_strict','positive_strict','gate_strict','fused_strict')
def transfer(native,utility,entry,current,predictions,*,selection='probability_strict'):
    """Use the network's measurement, sign and membership estimates on an externally ranked slate."""
    t=placement.plans()[selection]
    d=placement.base(native,utility,entry,current)
    a=placement.gate(predictions)
    source=dict(probability=a.mark,positive=a.positive,gate=a.gate,fused=a.raw)
    return placement.generate(d,{'fused':a},source,t)
def issue():
    g=c.note(BASE/'ensemble.json',NETWORK)
    assert not g['outcomes_opened'] and not g['setup']['assessed_labels']
    assert g['setup']['source']==c.code(g['setup']['source'])
    u=c.note(U/'registered.json',MERIT)
    p=c.read(c.pin(U/'registered.npz',u['scores']))
    c.eq(c.anchor()[c.SCORE_KEYS[0]][p['q']],p['incumbent'])
    ref=c.note(BASE/'rank/orders.json',REFERENCE)
    frozen=c.read(c.pin(BASE/'rank/orders.npz',ref['scores']),'q',*POLICIES)
    c.eq(frozen['q'],p['q'])
    bank=c.STORE/'corroboration_A'
    doc=c.note(bank/'orders.json',GP)
    assert not doc['labels_opened']
    legacy=c.read(c.pin(bank/'orders.npz',doc['scores']))
    c.eq(p['q'],legacy['q'])
    eligible=p['eligible'];seen=np.zeros(len(p['q']),bool)
    out={name:(p['incumbent'] if field is None else legacy[field])for name,field in LAYERS.items()}
    starts=list(out)
    for name in starts:
        c.eq(np.sort(out[name],axis=1),np.sort(p['incumbent'],axis=1))
    for k,h in enumerate(g['folds']):
        path=BASE/f'outer{k}'
        j=c.note(path/'issue.json',h)
        assert j['setup']==g['setup'] and j['k']==k and not j['samples']['held_labels']
        d=c.read(c.pin(path/'issue.npz',j['issued']))
        assert {key:c.sig(a)for key,a in d.items()}==j['fields']
        ix=np.searchsorted(p['q'],d['q'])
        c.eq(p['q'][ix],d['q'])
        assert not seen[ix].any()
        seen[ix]=True
        native=np.where(d['ids']>=0,eligible[d['ids']],-1)
        old=p['ids'][ix]
        inv=np.full((len(ix),c.T+1),-1,'i2')
        r=np.arange(len(ix))[:,None]
        inv[r,old]=np.arange(72)
        a=inv[r,native]
        c.eq(old[r,a],native)
        utility=p['utility'][ix][r,a];entry=p['entry'][ix][r,a]
        for basis in starts:
            for model in ('fused','source','decoy'):
                if basis not in ('unchanged','corroborated') and model!='fused':continue
                for plan in POLICIES if basis in ('unchanged','corroborated') and model=='fused' else ('probability_strict',):
                    label=basis+'__'+model+'__'+plan.split('_')[0]
                    target=out.setdefault(label,np.full_like(p['incumbent'],-1))
                    def call(t):
                        return transfer(native[t],utility[t],entry[t],out[basis][ix[t]],d[model][t],selection=plan)
                    for i in range(0,len(ix),256):
                        sl=slice(i,i+256)
                        value=call(sl)
                        if not i:
                            for check in ([19,8,17,8],[6]):c.eq(call(check),value[check])
                        c.eq(value[:,:3],out[basis][ix[sl],:3])
                        target[ix[sl]]=value
        c.log('SET COMPOSITION',k,len(ix),len(out))
    assert seen.all()
    for plan in POLICIES:
        c.eq(frozen[plan],out['unchanged__fused__'+plan.split('_')[0]])
    h=c.store(ROOT/'orders.npz',dict(q=p['q'],**out))
    stamp=c.save(ROOT/'orders.json',dict(scores=h,gp=GP,bank=NETWORK,labels_opened=False,
        paired=REFERENCE,merit=MERIT,source=c.code(('compose_sets20.py','expert_orders20.py','expert_read20.py')),
        signed={k:c.sig(z)for k,z in out.items()}))
    c.log('COMPOSED',stamp,h)
def read(stamp):
    from influence20 import assess
    pairs=[('corroborated__fused__probability',k)for k in (
        'corroborated','unchanged__fused__probability','false_agreement__fused__probability',
        'shrunk__fused__probability','corroborated__decoy__probability','corroborated__source__probability')]
    pairs+=[('corroborated__fused__'+n,'corroborated')for n in ('positive','gate','fused')]
    assess(ROOT,stamp,pairs)
if __name__=='__main__':
    {'issue':issue,'read':read}[sys.argv[1]](*sys.argv[2:])
