"""Local readout of sealed original development forecasts. No imports by fitting code."""
import admit20 as c
import numpy as np
from types import SimpleNamespace as NS
import csv,io,sys
assert not c.REMOTE
GRAPH='5c9aeb4ae78d1ed2fddd9bc3d66c9d23563e64838b934ea9fe6de767c1ee2db5'
SHIFTS='c9d5a7ead230134ce9b1110ed87c14c4d2a02ca2fb9f8a40f75c3e2ed09a52b9'
MASKED='790ee9544695c517c4c9c017e017ee876408bb7afa491fb928ce5f0cad993ab1'
SEEK={'aligned':'4108e866eb0d162243f508bb2237ba4ed9a5a9156296486f0b34b136acee1ef5',
      'classifier':'51c3965f226d4087fb298d352e3f778bc1ade75587507c6573035a576ac15013',
      'displaced':'912f953a41266280fcee24d89a05187b3b46946a70aae41229cb4f4457c3ffba'}
BASE=c.SCORE_KEYS[0]
def table(path,entries):
    keys=list(dict.fromkeys(k for item in entries for k in item))
    buf=io.StringIO()
    out=csv.DictWriter(buf,fieldnames=keys,delimiter='\t',lineterminator='\n')
    out.writeheader();out.writerows(entries)
    return c.write(path,lambda f:f.write(buf.getvalue().encode()))
def strata(a):
    p,q,x=a.p,a.q,a.x
    folder=c.LOCAL
    i=np.arange(len(q))[:,None];t=x['eligible']
    sign=p['signed'][q];on=sign>0;weak=sign<0
    cnt=p['n'][q];groups=p['groups'][q]
    def mark(*arrays):
        y=np.zeros((len(q),c.T+1),bool)
        for ids in arrays:
            assert ids.shape[0]==len(q) and ids.min()>=-1 and ids.max()<c.T
            y[i,ids]=True
        return y[:,:c.T]
    slot=np.zeros((len(q),72),'i2')
    for k in range(4):
        test=x['fold'][q]==k
        z=x['slate'+str(k)][q[test]]
        slot[test]=np.where(z>=0,t[z],-1)
    doc=c.note(folder/'summary/skeleton/search.json',GRAPH)
    assert not doc['held_observations']
    z=c.read(c.pin(folder/'skeleton/direct.npz',doc['files']['direct.npz']),'query','top','eligible')
    c.eq(z['query'],q);c.eq(z['eligible'],t)
    shift=c.read(c.pin(folder/'skeleton/shifts.npz',SHIFTS),'native','anonymous__both','q')
    c.eq(shift['q'],q)
    native=mark(slot)
    prior=mark(t[z['top'].reshape(len(q),-1)],shift['native'][q],shift['anonymous__both'][q])
    union=prior.copy()
    for key,tag in SEEK.items():
        pkt=c.read(c.pin(folder/'geometry_memory'/(key+'.npz'),tag),'q','rank','eligible')
        c.eq(pkt['q'],q);c.eq(pkt['eligible'],t)
        union[i,t[pkt['rank'].reshape(len(q),-1)]]=True
    info=folder/'summary/masked/fit'
    docs=c.note(info/'signed.json',MASKED)
    assert docs['count']==len(q) and not docs['labels_open']
    deep=np.zeros_like(union)
    for k in range(4):
        test=np.flatnonzero(x['fold'][q]==k);name=f'fold{k}.npz'
        receipt=c.note(info/f'fold{k}.json',docs['roles'][str(k)])
        assert not receipt['labels_open'] and not receipt['input']['overlap']
        packet=c.read(c.pin(folder/'masked/fit'/name,receipt['files'][name]),'q','native',*['top_'+u for u in SEEK])
        c.eq(packet['q'],q[test]);c.eq(packet['native'],slot[test])
        for name in SEEK:deep[test[:,None],packet['top_'+name]]=True
    missing=(cnt>0)&~(on&native).any(1);graph=(cnt>0)&~(on&prior).any(1)
    former=(cnt>0)&~(on&union).any(1);reachable=(on&deep).any(1)
    novel=former&reachable
    counts=[missing.sum(),graph.sum(),former.sum(),(missing&reachable).sum(),(graph&reachable).sum(),
            novel.sum(),np.unique(groups[novel]).size,(on&deep&~union).sum(),(weak&deep&~union).sum()]
    c.eq(counts,[949,732,579,474,282,143,65,195,349])
    c.log('CEILING',counts)
    return NS(primary=missing,prior=graph,former=former,added=novel,reach=reachable,
              native=native,deep=deep,union=union,signature=c.sig(novel))
def ready():
    g=c.archive()
    from score19 import control,bench
    p,original,q=control()
    x,_,role=c.roster(g)
    c.eq(role,q);c.eq(x['groups'][q],p['groups'][q])
    c.eq(x['fold'][q],p['fold'][q])
    c.eq(x['eligible'],np.flatnonzero(p['ok']))
    assert np.unique(p['groups']).size==3679 and (p['n']>0).sum()==18164
    anchors=c.anchor();base=anchors[BASE]
    m=bench.metrics(p,base)
    assert abs(m['map10'][p['n']>0].mean()-.769205)<.00000051
    c.eq([m['active'].sum(),m['weak'].sum(),m['hit1'].sum(),m['weak1'].sum()],[19564,7879,13375,1466])
    a=NS(p=p,q=q,controls=dict(**original,**anchors),x=x,base=base,bench=bench,reference=m)
    a.special=strata(a)
    return a

def audit(a,label,current,base=None):
    p,q=a.p,a.q
    source=BASE if base is None else base
    ref=a.controls[source]
    new=a.base.copy()
    assert current.shape==(len(q),10)and current.dtype.kind in 'iu'
    assert (current>=0).all()and (current<c.T).all()
    new[q]=current
    a.bench.validate(new,p['ok'])
    ledger=a.bench.row(p,label,new,ref,refname=source)
    previous=ref[q];yy=p['signed'][q];r=np.arange(len(q))[:,None]
    before=yy[r,previous];after=yy[r,current]
    gains=~(current[:,:,None]==previous[:,None,:]).any(2)
    lost=~(previous[:,:,None]==current[:,None,:]).any(2)
    c.eq(gains.sum(1),lost.sum(1))
    h=p['n']>0
    old=a.bench.metrics(p,ref);m=a.bench.metrics(p,new)
    effect=m['map10']-old['map10']
    group=p['groups']
    n=np.bincount(group[h]);u=np.bincount(group[h],weights=effect[h])
    high=np.argsort(-u)[:5]
    ledger.update(first_queries=int((current[:,0]!=previous[:,0]).sum()),
                  replaced=int(gains.sum()),replaced_rows=int(gains.any(1).sum()),
                  changed_groups=int(np.unique(group[q][effect[q]!=0]).size),
                  leave_group_min=float(((effect.sum()-u)/(h.sum()-n)).min()),
                  leave_five_best=float((effect.sum()-u[high].sum())/(h.sum()-n[high].sum())),
                  top1_active_gain=int(np.sum((after[:,0]==1)&(before[:,0]!=1))),
                  top1_active_loss=int(np.sum((after[:,0]!=1)&(before[:,0]==1))),
                  top1_weak_gain=int(np.sum((after[:,0]==-1)&(before[:,0]!=-1))),
                  top1_weak_loss=int(np.sum((after[:,0]!=-1)&(before[:,0]==-1))))
    def beyond(mask):
        return dict(additions=int(mask.sum()),active=int(np.sum(mask&(after>0))),
                    weak=int(np.sum(mask&(after<0))),queries=int(np.sum(np.any(mask,1))))
    origin=a.special
    for key,mask in [('outside',~origin.native[r,current]),('beyond_old',~origin.union[r,current]),
        ('extra_deep',~origin.union[r,current]&origin.deep[r,current])]:
        ledger.update({key+'_'+k:v for k,v in beyond(mask&gains).items()})
    checks=[]
    masks={'eligible':q>=0,'native_miss':origin.primary,'after_graphs':origin.prior,
           'new_143':origin.added,'without10':p['groups'][q]!=10,
           'without10or51':~np.isin(p['groups'][q],[10,51]),'similar':p['sim'][q]>=.5,
           'distant':p['sim'][q]<.5,'one_active':p['n'][q]==1,'multiple':p['n'][q]>1}
    masks.update({f'fold{j}':p['fold'][q]==j for j in range(4)})
    for key,mask in masks.items():
        pos=mask&h[q]
        checks.append(dict(name=label,scope=key,n=int(mask.sum()),positive=int(pos.sum()),
            map10=float(np.mean(m['map10'][q][pos])),delta=float(np.mean(effect[q][pos])),
            added=int(np.sum((gains&(after==1))[mask])),lost=int(np.sum((lost&(before==1))[mask])),
            new_hit=int(np.sum(((after>0).any(1)&~(before>0).any(1))[mask])),
            active_queries=int(np.sum((after[mask]>0).any(1))),weak_delta=int(np.sum((after[mask]<0))-np.sum((before[mask]<0))),
            first_delta=int(np.sum(after[mask,0]>0)-np.sum(before[mask,0]>0))))
    return ledger,checks

if __name__=='__main__':
    a=ready()
    for tag in c.SCORE_KEYS:
        rec,_=audit(a,tag,a.controls[tag][a.q])
        c.log('ANCHOR',tag,rec['map10'],rec['active'],rec['weak'],rec['leave_five_best'])

