"""Account for the complete development AP gap with the current ordered slate.

Only unique targets independently nominated on the eligible later rows can
extend the observed ten. Probe columns and wrong-role offers are ineligible.
The resulting opportunities are label-aware diagnostics, never forecasts.
"""
import sys
import numpy as np
from direct_replay22 import h, sha, table, HERE, paired, labels, bands, curve, Audit
from early_issue22 import BANK, PACK, ROOT, read_order, apply
OFFERS='69200b4fc83499fc3dea0a5e3d34fc36b659a83e2f0e3b0e688d1d3be6dc0841'
INPUT='3f75c4fc73a79360dea98cc8745ba05267766f78db245553c47a51cd5c84963b'
SEALED='9c5e420b54a966f8253665fe33d13546d8f28c93d3cf6ca0deb2730f105cf1ef'
SOURCES=('common','documented','transfer','core','plus_w','through19','no_bitset','chemical')


def bank():
    p=h.OUT/'corroboration'
    head=h.file(h.check(p/'input.json',INPUT))
    assert head['digest']==OFFERS
    src=h.check(p/'input.npz',OFFERS)
    with np.load(src,allow_pickle=False)as data:
        def read(k):
            v=data[k]
            assert h.sig(v)==head['fields'][k]['digest']
            return v
        q=read('q')
        axis=read('axis')
        role=read('role')
        h.eq(q,np.delete(np.arange(h.N),15874))
        nested=np.zeros((len(q),72),dtype='i2')
        for k in range(4):
            nested[role==k]=read(f'held{k}{k}_ids')
        assert np.isin(nested,np.r_[axis,h.P]).all()
        sources={k:read(k+'_ids')for k in SOURCES}
        for v in sources.values():
            assert v.shape==(len(q),24) and np.isin(v,axis).all()
            assert np.all(np.diff(np.sort(v,axis=1),axis=1)>0)
    return q,axis,role,nested,sources


def compute(dest):
    dest.mkdir(exist_ok=False,parents=True)
    q,axis,role,nested,sources=bank()
    issued=h.file(h.check(ROOT/'firstA/issued.json',SEALED))
    offers={}
    models={}
    for m,suffix in [('ind','A'),('joint','B')]:
        base=read_order(m,'target')
        x=base.copy()
        if m=='joint':
            policies=h.read(h.check(ROOT/'firstA/joint_target.npz',issued['policies']['joint_target']))
            x=apply(base,policies['council_200_015'])
        h.eq(x[:,0],base[:,0]);h.eq(np.sort(x,1),np.sort(base,1))
        panel=np.zeros((len(q),26),dtype='i2')
        path=h.ARCHIVE/('multiyear_rkCorro'+suffix)
        c=h.file(h.check(path/'run.json',issued['inputs'][m+'_full']))
        for k in range(4):
            d=path/(m+str(k)+'_full')
            note=h.file(h.check(d/'scores.json',c['scores'][str(k)]))
            v=h.read(h.check(d/'predictions.npz',note['forecast']),'q','axis','ids')
            h.eq(v['q'],q[role==k]);h.eq(v['axis'],axis)
            panel[role==k]=v['ids']
        assert np.isin(panel,axis).all()
        offers[m]=panel;models[m]=x
    a=Audit()
    h.eq(role,a.fold[q]);h.eq(axis,np.flatnonzero(a.ok))
    parts=[];strata=[];components=[];additional=[];pairs=[]
    sub=bands(a)
    yes,weak=a.acc
    eligible=np.zeros(h.FULL,bool);eligible[q]=True
    assert not eligible[15874]
    # Use a byte per address for a compact set. Column P is only padding.
    seen=np.zeros((h.FULL,h.P+1),bool)
    def get_counts(addresses):
        mask=seen[addresses//h.P,addresses%h.P]
        return mask,np.bincount(addresses[mask]//h.P,minlength=h.FULL)
    def insert(idx,proposals):
        assert proposals.min()>=0 and proposals.max()<=h.P and len(idx)==len(proposals)
        seen[idx[:,None],proposals]=True
        seen[:,h.P]=False
    def known(idx):
        return seen[idx//h.P,idx%h.P]
    amt=np.maximum(1,a.yes)
    for m,x in models.items():
        old=h.read(BANK/'reconstructed.npz',m+'_xx')[m+'_xx']
        cur=curve(a,x);before=curve(a,old)
        x0=labels(a,x)
        on=x0[:,0]==1
        p=cur['active'][:,-1]
        observed=cur['ap'][:,-1]
        fixed=np.where(on,p,np.r_[0.,np.cumsum(np.arange(1,11)/np.arange(2,12))][p])/amt
        ordered=p/amt
        assert np.min(fixed-observed)>-1.e-10 and np.min(ordered-fixed)>-1.e-10
        current=ordered.copy()
        bins={'order_after_first':fixed-observed,'first_choice':ordered-fixed}
        variants=[('returned',np.arange(h.FULL),x),('contest',q,offers[m]),('nested',q,nested)]
        variants.extend((k,q,sources[k]) for k in SOURCES)
        seen.fill(False)
        for name,idx,z in variants:
            insert(idx,z)
            mask,cnt=get_counts(yes)
            bad,neg=get_counts(weak)
            ceiling=cnt.clip(max=10)/amt
            if name=='returned':
                assert np.array_equal(cnt,p)
                h.eq(neg,cur['weak'][:,9])
                actual=mask
                actualbad=bad
            if name=='contest':contest=ceiling
            if name=='nested':primary=ceiling
            for tag,b in [('all',np.ones(h.FULL,bool)),('later_eligible',eligible)]:
                ix=b&a.pos
                parts.append(dict(mode=m,scope=tag,set=name,rows=int(b.sum()),positive=int(ix.sum()),
                             candidates=int(seen[b].sum()),active=int(cnt[b].sum()),weak=int(neg[b].sum()),
                             any_active=int((cnt[b]>0).sum()),unreachable=int(a.yes[b].sum()-cnt[b].sum()),
                             ceiling=ceiling[ix].mean(),marginal=(ceiling-current)[ix].mean()))
            current=ceiling
        bins.update(contest=contest-ordered,nested=primary-contest,history=current-primary)
        possible=a.yes.clip(max=10)/amt
        bins['outside_offers']=possible-current
        bins['capacity']=a.pos.astype(float)-possible
        assert np.allclose(observed+sum(bins.values()),a.pos.astype(float))
        reach=known(yes);badreach=known(weak)
        for tag,b in dict(sub,later_eligible=eligible).items():
            ix=b&a.pos
            if not ix.any():continue
            denom=(1.-observed[ix]).mean()
            for name,value in bins.items():
                assert np.min(value)>=-1.e-10
                d=paired(value[ix],a.groups[ix])
                components.append(dict(mode=m,scope=tag,component=name,n=int(ix.sum()),groups=d['groups'],
                    actual=observed[ix].mean(),gap=denom,value=d['delta'],lo=d.get('lo',np.nan),
                    hi=d.get('hi',np.nan),fraction=d['delta']/denom))
        # Classify measured pairs on the exact roster. Include targets that
        # have no observed active, and avoid inventing an assay for any blank.
        seen.fill(False)
        insert(np.arange(h.FULL),old)
        for name,idx,ok,possible_mask in [('active',yes,actual,reach),('weak',weak,actualbad,badreach)]:
            prior=known(idx)
            qid,t=idx//h.P,idx%h.P
            firstpos=np.zeros(len(idx),dtype=int)
            hit,j=np.nonzero(x[qid]==t[:,None])
            firstpos[hit]=j+1
            h.eq(firstpos>0,ok)
            for key,field in [('family',a.family[t]),('support',a.support[t])]:
                for category in np.unique(field):
                    take=field==category
                    for tag,submask in [('all',take),('eligible',take&eligible[qid]),
                                        ('distant',take&eligible[qid]&(a.sim[qid]<.5))]:
                        if not submask.any():continue
                        low=prior[submask].astype(float);high=ok[submask].astype(float)
                        missed=possible_mask[submask]&~ok[submask]
                        d=paired(high-low,a.groups[qid[submask]])
                        strata.append(dict(mode=m,measurement=name,scope=tag,axis=key,subset=category,
                            n=int(submask.sum()),targets=len(np.unique(t[submask])),groups=d['groups'],
                            at1=int((firstpos[submask]==1).sum()),at3=int(((firstpos[submask]>0)&(firstpos[submask]<=3)).sum()),
                            old=int(low.sum()),now=int(high.sum()),gain=int(((high>0)&(low==0)).sum()),
                            loss=int(((high==0)&(low>0)).sum()),delta=d['delta'],lo=d.get('lo',np.nan),hi=d.get('hi',np.nan),
                            additional=int(missed.sum()),outside=int((~possible_mask[submask]).sum())))
        # Stand-alone increments over the current ten remove the dependence on
        # one arbitrary sequence of adding history banks.
        for name,z in [('contest',offers[m]),('nested',nested),*sources.items()]:
            seen.fill(False)
            insert(np.arange(h.FULL),x)
            insert(q,z)
            mask,cnt=get_counts(yes);bad,neg=get_counts(weak)
            ix=eligible&a.pos
            delta=(cnt.clip(max=10)/amt-ordered)[ix]
            d=paired(delta,a.groups[ix])
            additional.append(dict(mode=m,proposal=name,slots=z.shape[1],candidates=int(seen[q].sum()-10*len(q)),
                new_active=int((mask&~actual).sum()),new_weak=int((bad&~actualbad).sum()),
                new_queries=int(((p==0)&(cnt>0)).sum()),gain=d['delta'],lo=d['lo'],hi=d['hi']))
        # Opposite-sign measurements, with all pair counts exactly conserved.
        where=np.flatnonzero(a.mix)
        A=cur['active'][where,9]
        W=cur['weak'][where,9]
        ca=a.yes[where];cw=a.no[where]
        right=((x0[where]==1)*(cw[:,None]-cur['weak'][where])).sum(1)-A*(cw-W)
        for tag,v in [('both_active_first',right),('both_weak_first',A*W-right),
                      ('active_only',A*(cw-W)),('weak_only',W*(ca-A)),('neither',(ca-A)*(cw-W))]:
            assert (v>=0).all()
            pairs.append(dict(mode=m,state=tag,pairs=v.sum(),queries=(v>0).sum()))
        assert sum(p['pairs']for p in pairs if p['mode']==m)==np.dot(ca,cw)
        print(m,float(observed[a.pos].mean()),{k:round(float(z[a.pos].mean()),6)for k,z in bins.items()},flush=True)
    result={k:table(dest,k,v)for k,v in [('ladder',parts),('strata',strata),('decomposition',components),
                                         ('sources',additional),('pairs',pairs)]}
    h.report(dest/'verified.json',dict(early=SEALED,roster=PACK,method=sha(__file__),
             history=OFFERS,manifest=INPUT,labels=h.BANK,tables=result,diagnostic=True,
             predictor=False,orders={m:h.sig(t)for m,t in models.items()}))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    compute(ROOT/sys.argv[1])
