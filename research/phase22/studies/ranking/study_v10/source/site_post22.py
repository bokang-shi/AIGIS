"""Paired score, sensitivity and donor structure for the sealed top-two rule."""
from site_confirm22 import *
from site_assess22 import current
from readout import Audit,paired
def decode(key):
    p=PATH/(key+'.json')
    m=file(p);check(HERE/'site_confirm22.py',m['source'])
    check(PATH/'manifest.json',m['read'])
    candidates=read(check(p.with_suffix('.npz'),m['packet']))
    source,q=initial();eq(candidates.pop('q'),q)
    masks={}
    for k,packed in candidates.items():
        active=np.unpackbits(packed,axis=-1,count=len(q),bitorder='little').astype(bool)
        assert sig(active)==m['issued'][k]['raw']and sig(source[k])==m['issued'][k]['orders']
        masks[k]=active
    return NS(source=source,q=q,seal=sha(p),methods=m['methods'],tags=m['filters'],changes=masks)
def differences(h,study,key):
    base,mode,ref=current(h,study.source[key],key,study.q)
    alternative=base.copy();alternative[study.q,:2]=base[study.q,:2][:,::-1]
    swap=h.flags(alternative)
    fields={k:swap[k]-ref[k]for k in ('map10','a1','w1','choice')}
    eq(swap['a10'],ref['a10']);eq(swap['w10'],ref['w10'])
    return NS(**fields,base=base,mode=mode,initial=h.summary(ref))
def audit(h,z,q,changed,full=False):
    x=z.initial
    take=q[changed]
    gain=z.map10[take]
    choice=z.choice[take]
    raw=dict(changed=len(take),active=int(z.a1[take].sum()),weak=int(z.w1[take].sum()),
          map10=x['map10']+gain.sum()/h.pos.sum(),choice=x['choice']+choice.sum()/h.mix.sum(),
          active_up=int((z.a1[take]>0).sum()),active_down=int((z.a1[take]<0).sum()),
          weak_up=int((z.w1[take]>0).sum()),weak_down=int((z.w1[take]<0).sum()),
          corrected=round(z.map10[take][h.groups[take]==78].sum()/h.pos.sum(),10),
          outside=round(z.map10[take][h.groups[take]!=78].sum()/np.sum(h.pos&(h.groups!=78)),10))
    if full:
        v=np.zeros(FULL)
        v[take]=gain
        raw['ap']=paired(v[h.pos],h.groups[h.pos])
        v[take]=choice
        raw['conditional']=paired(v[h.mix],h.groups[h.mix])
    return raw
def family(h,r,study):
    d=r.d;t,_=trusted()
    # Identified during exploratory error analysis, never a selector.
    group=78;j=np.flatnonzero(h.groups[study.q]==group)
    keys=study.source['joint'][j,:2]
    assert int(np.sum((keys==np.asarray([711,513])).all(1)))>=70
    idx=np.searchsorted(d.pair,513*P+711)
    x=np.arange(*d.ptr[idx:idx+2])
    description={}
    for code,mask in r.selected.items():
        use=x[mask[x]]
        pos=use[d.polarity[use]>0];neg=use[d.polarity[use]<0]
        def contrast(w):
            return dict(n=len(w),scaffolds=len(np.unique(d.scaffold[w])),papers=len(np.unique(t.doc[w])),
                   exact=t.exact[w].sum(),matched=t.complete[w].sum(),
                   pX_median_margin=float(np.nanmedian(t.px[w,0]-t.px[w,1]))if np.any(t.numeric[w])else None,
                   year_count={str(int(k)):int(np.sum(t.day[w]==k))for k in np.unique(t.day[w])},
                   endpoint_count={str(int(k)):int(np.sum(t.e[w,0]==k))for k in np.unique(t.e[w,0])})
        i=list(r.selected).index(code)
        description[code]=dict(supports_challenge=contrast(pos),supports_leader=contrast(neg),
                         eligible=bool(r.active[i,idx]),earlier_direction=float(r.prior[i,idx]))
    documents={}
    for doc in np.unique(t.doc[x]):
        use=x[t.doc[x,0]==doc]
        documents[int(doc)]=dict(n=len(use),positive=int((d.polarity[use]>0).sum()),
             endpoint=np.unique(t.e[use]).tolist(),year=np.unique(t.year[use]).tolist(),exact=int(t.exact[use].sum()),
             numeric=int(t.numeric[use].sum()),series=len(np.unique(d.scaffold[use])))
    return dict(scaffolds=len(np.unique(d.scaffold[x])),papers=documents,groups=description,
                digest=sig(t.entry[x]),development_group=group)
def main(key):
    h=Audit();s=decode(key);r=register()
    groups=family(h,r,s)
    cells={}
    for mode,values in s.changes.items():
        z=differences(h,s,mode);rows={}
        for i,name in enumerate(s.methods):
            control={}
            for j,tag in enumerate(s.tags):
                if i and tag not in ('strict','framework','matched'):continue
                control[tag]=audit(h,z,s.q,values[i,j],full=(not i or tag=='strict'))
            rows[name]=control
        cells[mode]=dict(base=z.initial,comparisons=rows)
        print(mode,len(rows),len(rows['polarity']))
        if mode in ('ind','joint'):
            for k,v in rows['polarity'].items():
                print(k,v['changed'],v['active'],v['weak'],round(v['map10'],7),round(v['outside'],6))
    report(PATH/(key+'_assess.json'),dict(program=sha(Path(__file__)),seal=s.seal,scores=cells,account=groups,
          bank=BANK,reader=sha(HERE/'readout.py')))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('name')
    main(a.parse_args().name)
