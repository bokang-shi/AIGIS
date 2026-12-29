"""Matched absolute-score comparison, with retrieval-only and response-only controls.

The complete set of 31,224 eligible observations is fixed. Historical
positive, exposure, conditional, ordering and product scores are read from
the full-axis model after all score extraction has finished. Every rule is
compared on exactly the same measured target addresses.
"""
from preference_scale22 import *
from preference_unary_read22 import auc,Audit,links
from preference_read22 import input_check
from readout import paired
from prior_absolute22 import PACK,KEYS,H,ORD
from isomer_experts22 import agreement
def prior(d):
    p=ARCHIVE/'priorSign/prior.json';m=file(p)
    assert m['archive']==H and m['queries']==PACK and m['bank']==ORD and m['keys']==KEYS
    check(HERE/'prior_absolute22.py',m['script'])
    x=read(check(p.with_suffix('.npz'),m['output']))
    for k in ('q','axis','keys'):eq(x[k],getattr(d,k))
    eq(x['fold'],roster()['fold'][d.q])
    assert x['heads'].tolist()==['positive','survey','sign','rank']
    assert sig(x['values'])==m['values']and np.isfinite(x['values']).all()
    arms={};counts={}
    for name,u in zip(x['arms'],np.moveaxis(x['values'],1,0)):
        score,presence,sign,rank=u.T.astype('f8')
        joint=expit(presence)*expit(sign)
        active=.5*(expit(score)+joint)
        for method,base in [('direct',score),('coverage',presence),('sign',sign),('rank',rank),('active',active),('factorized',joint)]:
            arms[str(name)+'_prior_'+method]=base
    return arms,sha(p)
def subject(tag,legacy=False):
    p=DEST/(tag+'.json');m=file(p)
    check(HERE/'preference_scale22.py',m['implementation'])
    d,unary,archive=recover(m['source']);assert archive==m['history']
    t=read(check(p.with_suffix('.npz'),m['outputs']))
    assert sig(t['terms'])==m['forecasts'];eq(t['keys'],d.keys)
    s={str(k):v for k,v in zip(t['rule'],t['terms'].T)}
    sequence=['ranked','mixture__budget','mixture__primary','response__primary','mixture__extend','response__separate',
          'contest__primary','contest__extend','large__primary','large__budget','large__endorsement','large__extend']
    rows={}
    for kind in ('joint','ind','original_joint','original_ind'):
        for rule in sequence:
            name=kind+'__'+rule
            if name in s:rows[name]=s[name].astype('f8')
    for key in ('common','response_strict','chemical','documented','blend','ind__common__tested3',
                'joint__common__tested3','ind__common__chosen3','joint__common__chosen3'):
        rows[key]=unary[key]
    raw=None
    if legacy:
        table,raw=prior(d)
        rows.update(table)
        new=candidates(d.q)
        for case in ['ind','joint']:
            first=(d.keys%P==new[case][d.keys//P,0]).astype('f8')
            for name,score in table.items():
                if '_prior_sign'in name:
                    rows[case+'__lead_'+name]=first+.96*expit(score)
    return d,rows,dict(formulas=sha(p),sources=archive,prior=raw)
def target_auc(t,ids,labels):
    common=np.intersect1d(ids[labels],ids[~labels])
    index={k:np.flatnonzero(ids==k)for k in common}
    points=[agreement(np.where(labels[iv],1.,-1.),t[iv])for iv in index.values()]
    return np.mean(points)
def paired_scores(t,h,d,p,mask,reference,compute_targets=False):
    where=mask[d.keys//P]
    records=d.keys[where];groups=h.groups[records//P]
    y=np.isin(records,h.acc[0])
    assert np.array_equal(~y,np.isin(records,h.acc[1]))
    query=mask[p.q]
    unique,j,n=np.unique(p.q[query],return_counts=True,return_inverse=True)
    dest=h.groups[unique]
    def fields(pred):
        a,g=auc(pred[where],y)
        left=pred[p.left[query]];right=pred[p.right[query]]
        z=np.bincount(j,weights=.5+.5*np.sign(left-right))/n
        return a,g,z
    baseline,initial,b=fields(t[reference])
    rows={}
    for name,v in t.items():
        a,g,r=fields(v)
        change=paired(baseline-a+initial-g,groups)
        shift=paired(b-r,dest)
        fixed=target_auc(v[where],records%P,y)if compute_targets else None
        rows[name]=dict(auroc=a,concordance=r.mean(),macro_auroc=fixed,change=change,shift=shift,
                        higher=int((b>r).sum()),lower=int((b<r).sum()))
    return dict(primary=reference,positive=int(y.sum()),weak=int((~y).sum()),measured=len(np.unique(records//P)),
           groups=len(np.unique(groups)),opposed=len(unique),comparisons=int(query.sum()),scores=rows)
def test(tag,output,legacy):
    d,raw,refs=subject(tag,legacy)
    h=Audit();p=links(h,d)
    result={}
    for mode in ('ind','joint'):
        reference=mode+'__large__primary'
        keep={k:v for k,v in raw.items()if not k.startswith((('ind'if mode=='joint'else'joint')+'__','original_'+('ind'if mode=='joint'else'joint')+'__'))}
        sub={k:v for k,v in keep.items()if k in (reference,mode+'__ranked','blend','common','response_strict',mode+'__contest__extend',
               mode+'__mixture__primary',mode+'__large__budget',mode+'__response__primary',mode+'__large__endorsement','combined_prior_sign')}
        masks={'overall':np.ones(FULL,bool),'mixed':h.mix,'near':h.sim>=.6,'far':h.sim<.4,
             'rest':~np.isin(h.groups,[7,10,20,21]),'outside':~np.isin(h.groups,[7,10,20,21,33])}
        for k in range(4):masks['role'+str(k)]=h.fold==k
        record={}
        for name,mask in masks.items():
            use=keep if name in ('overall','mixed')else sub
            outcome=paired_scores(use,h,d,p,mask,reference,compute_targets=name in ('overall','mixed'))
            record[name]=outcome
            if name in ('mixed','overall'):
                candidates0=[k for k in use if '_prior_'in k and '__lead_'not in k]
                for key in [reference,mode+'__ranked','blend',mode+'__mixture__primary']+(
                    [max(candidates0,key=lambda k:outcome['scores'][k]['auroc'])]if candidates0 else []):
                    u=outcome['scores'][key]
                    print(mode,name,key,*[round(u[k],5)for k in ('auroc','macro_auroc','concordance')],
                         *[round(u['change'][k],5)for k in ('delta','lo','hi')])
        result[mode]=record
    report(DEST/(output+'.json'),dict(input=refs,software=sha(Path(__file__)),data=BANK,
         controller=sha(HERE/'preference_unary_read22.py'),legacy=legacy,design=sha(HERE/'prior_absolute22.py'),summary=result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('result');p.add_argument('--legacy',action='store_true')
    a=p.parse_args();test(a.tag,a.result,a.legacy)
