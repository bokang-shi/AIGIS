"""Paired comparisons after calibration and forecast commitments."""
from conditional_risk_fit22 import *
from portable.conditional_risk22 import propose

def forecast(name):
    root=DEST/name
    p=root/'actions.json';body=file(p)
    assert body['apparatus']==sha(HERE/'conditional_risk_fit22.py')
    assert body['operator']==sha(HERE/'portable/conditional_risk22.py')
    assert not body['labels']and body['source']==INPUT
    assert len(body['protocols'])==40
    raw=read(check(root/'actions.npz',body['packet']))
    params=read(check(root/'coefs.npz',body['weights']))
    for k,x in raw.items():assert sig(x)==body['fields'][k]
    base,sub,owners,groups=context()
    for k,x in base.items():eq(x,raw[k])
    eq(params['assign'],sub)
    assert body['conditions']==name and tuple(body['experts'])==STUDIES[name]
    cards,matrix=heads(STUDIES[name])
    assert cards==body['inputs']
    for mode in range(2):
        for role in range(4):
            allq=np.flatnonzero(raw['fold']==role)
            x=channels(matrix[allq,mode])
            for fold in range(5):
                key=f'm{mode}r{role}s{fold}';st=sub[allq]==fold
                item=next(r for r in body['protocols']if r['key']==key)
                assert item['held']==sig(base['q'][allq[st]]) and item['fit']==sig(base['q'][allq[~st]])
                batch=issue(x[st],params[key+'_stats'],params[key+'_weights'])
                for k,v in batch.items():eq(raw[k][allq[st],mode],v.astype('f'))
    del matrix,params
    out={}
    for i,mode in enumerate(('ind','joint')):
        prior=raw['target'][:,i]
        score={k:raw[k][:,i]for k in KEYS}
        def one(charge,margin,end):
            return propose(prior,prior,score,charge,margin,end)
        issued={'standard':one(.16,.02,7),'strict':one(.1,.05,6),
                'guarded':one(.04,.08,6),'tight':one(0.,.04,5),
                'cautious':one(.08,.02,6),'protect':one(.45,.04,7),
                'wider':one(.12,.04,10),'open':one(.10,0.,10),
                'minimal':one(0.,0.,5),'firm':one(.30,.08,7)}
        for tag,order0 in issued.items():out[mode+'_'+tag]=order0
    p0=root/'final.npz';assert not p0.exists()
    npz(p0,**out)
    report(root/'issue.json',dict(forecast=sha(p0),orders={k:sig(v)for k,v in out.items()},labels=False,
           prior=sha(p),script=sha(Path(__file__)),source=INPUT,primary='standard'))
    return sha(root/'issue.json')
def assess(name,h):
    from readout import Audit,paired
    root=DEST/name
    p=root/'issue.json';doc=file(check(p,h))
    assert not doc['labels']and doc['script']==sha(Path(__file__))
    orders=read(check(root/'final.npz',doc['forecast']))
    for k,x in orders.items():assert sig(x)==doc['orders'][k]
    ref,sub,owner,group=context();q=ref['q'];a=Audit()
    eq(a.groups[q],group);eq(a.fold[q],ref['fold'])
    stats={}
    for i,mode in enumerate(('ind','joint')):
        base=a.starts[mode].copy();base[q]=ref['target'][:,i]
        prior=a.flags(base)
        stats[mode]=dict(orders=sig(base),initial=a.summary(prior),arms={})
        masks=dict(all=a.pos,mixed=a.mix,weak=a.no>0,nonKIT=a.pos&~np.isin(a.groups,
             np.unique(a.groups[a.acc[0][a.acc[0]%P==563]//P])),distant=a.pos&(a.sim<.5)&(a.all<N))
        for key,v in orders.items():
            if not key.startswith(mode+'_'):continue
            prior_key=key[len(mode)+1:]
            proposed=base.copy();proposed[q]=v
            eq(base[:,0],proposed[:,0]);eq(np.sort(base,axis=1),np.sort(proposed,axis=1))
            after=a.flags(proposed)
            for label in ('a1','w1','a10','w10','hit10','recall10'):eq(prior[label],after[label])
            effects={}
            for label,measure in (('all','map10'),('mixed','choice'),('weak','w3'),
                    ('a3','a3'),('nonKIT','map10'),('distant','map10')):
                delta=after[measure]-prior[measure]
                mask=masks[label]if label!='a3'else a.pos
                prop=paired(delta[mask],a.groups[mask])
                effects[label]=dict(net=delta[mask].sum(),gains=np.maximum(0,delta[mask]).sum(),
                       losses=-np.minimum(0,delta[mask]).sum(),improved=(delta[mask]>0).sum(),
                       declined=(delta[mask]<0).sum(),by_role=[delta[q][ref['fold']==r].sum()for r in range(4)],**prop)
            result=a.summary(after)
            changed=int((base!=proposed).any(1).sum())
            stats[mode]['arms'][prior_key]=dict(changed=changed,metrics=result,paired=effects,forecast=sig(proposed))
            log(name,mode,prior_key,changed,round(result['map10'],7),
                effects['a3']['net'],effects['weak']['net'],round(effects['mixed']['delta'],6))
    report(root/'outcomes.json',dict(issued=h,cohort=BANK,reader=sha(Path(__file__)),stats=stats))
    log('graded',name,sha(root/'outcomes.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('models',nargs='+',choices=tuple(STUDIES))
    for k in p.parse_args().models:assess(k,forecast(k))
