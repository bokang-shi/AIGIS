"""Score unsigned assay contests after all support rules were issued.

The confidence intervals condition on this development-selected rule.
They do not cover the uncertainty of model and threshold selection.
"""
from preference_issue22 import *
from readout import Audit,paired
from isomer_compare22 import links,assess_reversible,accuracy
from isomer_experts22 import agreement
def input_check(tag):
    d=questions();path=DEST/(tag+'.json');m=file(path)
    check(HERE/'preference_issue22.py',m['code'])
    check(HERE/'preference_gate22.py',m['function'])
    assert d.doc==m['addresses']and ledger().digest==m['ledger']
    for k,val in m['inputs'].items():check(TESTS/(('response'if k=='pair'else k)+'.json'),val)
    x=read(check(path.with_suffix('.npz'),m['data']))
    assert np.all(np.diff(x['keys'])>0)and len(x['keys'])==m['count']
    pair={k:v for k,v in zip(x['names'],x['output'])}
    totals={k:v for k,v in zip(x['terms'],x['absolute'])}
    for k,v in pair.items():assert sig(v)==m['orders'][k]
    for k,v in totals.items():assert sig(v)==m['terminal'][k]
    return NS(d=d,pair=pair,absolute=totals,keys=x['keys'],up=x['up'],down=x['down'],receipt=sha(path))
def unary(t,h):
    q=t.d.keys//P;axis=t.d.keys%P
    truth=np.isin(t.d.keys,h.acc[0]);weak=np.isin(t.d.keys,h.acc[1])
    assert np.all(truth^weak)
    masks={'all':np.ones(len(q),bool),'mixed':h.mix[q],'far':h.sim[q]<.4,'near':h.sim[q]>=.6}
    out={}
    for key,keep in masks.items():
        an=axis[keep];y=truth[keep]
        groups=[an==u for u in np.intersect1d(an[y],an[~y])]
        results={}
        for k,v in t.absolute.items():
            x=v[keep]
            results[k]=dict(pooled=agreement(np.where(y,1.,-1.),x),
                    target_average=np.mean([agreement(np.where(y[m],1.,-1.),x[m])for m in groups]))
        out[key]=dict(positives=int(y.sum()),negatives=int((~y).sum()),receptors=len(groups),scores=results)
    return out
def aggregate(h,p,values):
    q,where,n=np.unique(p.q,return_inverse=True,return_counts=True)
    g=h.groups[q];fields={}
    for k in ('repeated','graph','paired','blend','substitute_chemical','substitute_documented'):
        if k not in values:continue
        x=.5+.5*np.sign(values[k]);fields[k]=np.bincount(where,weights=x)/n
    identifiers=np.unique(g);out=[]
    for group in identifiers:
        sel=g==group
        raw={k:v[sel].mean()for k,v in fields.items()}
        out.append(dict(id=int(group),n=int(sel.sum()),coverage=int(n[sel].sum()),values=raw,
             delta=raw['repeated']-raw['graph'],total=int(sel.sum())*(raw['repeated']-raw['graph'])))
    return sorted(out,key=lambda a:-abs(a['total']))
def verify(tag):
    t=input_check(tag);h=Audit();p=links(h,t.d)
    key=p.q.astype('i8')*(P*P)+p.pair
    ix=np.searchsorted(t.keys,key)
    eq(t.keys[ix],key)
    r={k:v[ix]*p.direction for k,v in t.pair.items()}
    m=np.minimum(t.up[ix],t.down[ix]);y=t.up[ix]+t.down[ix]
    group=aggregate(h,p,r)
    low=np.arange(len(key))
    screens=dict(all=key>0,none=y==0,one_way=(y>0)&(m==0),some=m==1,
        repeated=m>=2,many=m>=10,rare=(m>=2)&(m<10),far=h.sim[p.q]<.4,near=h.sim[p.q]>=.6,
        middle=(h.sim[p.q]>=.4)&(h.sim[p.q]<.6),outside=~np.isin(h.groups[p.q],[7,10,20,21]),
        outside_largest=~np.isin(h.groups[p.q],np.asarray([b['id']for b in group[:3]])))
    for k in range(4):screens['role'+str(k)]=h.fold[p.q]==k
    subsets={}
    keys=[k for k in ('repeated','blend','graph','paired','only_chemical','only_documented','substitute_chemical',
           'substitute_documented','substitute_reassigned','substitute_core','unary_has_record')if k in r]
    for name,keep in screens.items():
        if not keep.any():continue
        subset=accuracy(h,p,r,keep,'repeated')
        subsets[name]=subset
        if name in ('all','far','near','outside','outside_largest','role0','role1','role2','role3'):
            print(name,subset['molecules'],subset['groups'],' '.join(k+'='+str(round(subset['estimates'][k]['mean'],5))for k in keys))
    active=assess_reversible(h,p,r,screens['all'],'repeated')
    ordered=unary(t,h)
    print('most impactful',[(v['id'],round(v['total'],1))for v in group[:8]])
    for k in ('graph','paired','blend','substitute_chemical'):
        a=subsets['all']['estimates'][k]
        print('versus',k,a['wins'],a['losses'],*[round(a['paired_by_group'][u],6)for u in ('delta','lo','hi','minusthree','equalgroup')])
    print('top',[(k,round(v['mean'],5))for k,v in sorted(subsets['all']['estimates'].items(),key=lambda s:-s[1]['mean'])[:9]])
    report(DEST/(tag+'_summary.json'),dict(reader=sha(Path(__file__)),source=t.receipt,
        comparison=sha(HERE/'isomer_compare22.py'),evaluator=sha(HERE/'readout.py'),development=BANK,
        conditional=subsets,by_pair=active,group=group,unary=ordered))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+')
    for tag in p.parse_args().tags:verify(tag)
