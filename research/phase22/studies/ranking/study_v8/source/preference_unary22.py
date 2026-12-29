"""Turn local receptor competition into an absolute assay score.

Each requested target is evaluated against ten nominated alternatives
from a pre-issued list. No measured receptor set for that query, or sign
information from the development cohort, contributes to the gate. Self
comparisons are omitted. The historical graph list requires no development
labels to train. The held Independent and Joint lists are separate controls.
"""
from preference_issue22 import *
from extended_offer22 import release,packets
from scipy.special import expit
from types import SimpleNamespace as NS
def weights_for(r,t,panel):
    row,top=t[:,None],panel
    valid=top!=row
    rank=np.cumsum(valid,axis=1)
    up,down=historical(r.address,r.table,P,row,top)
    quantity=up+down
    score=np.minimum(up,down)
    return NS(n=score,m=quantity,valid=valid,order=rank,up=up,down=down)
def qualify(d,cap):
    ok=d.valid&(d.order<=cap)
    count=d.n>=2
    shared=d.m>=10
    ranked=np.where(ok,1./np.maximum(1.,d.order)**1.2,0.)
    evidence=np.maximum(0.,np.log1p(d.m)-1.)
    def mean(w):return (count*w).sum(1)/w.sum(1).clip(min=1.e-8)
    return dict(chosen=((d.order==1)&ok&count).any(1),any=(ok&count).any(1),fraction=mean(ok),
                 inverse=mean(ranked),paired=mean(ranked*evidence),tested=(ok&shared).any(1),
                 majority=(count&ok).sum(1)>=np.minimum(2,cap))
def apply(graph,reply,d,cap=3):
    mixture=qualify(d,cap)
    return {k:graph+.5*f*(reply-graph)for k,f in mixture.items()}
def query_scope(q):
    ref=packets(q)
    x=release('common')
    eq(q,x.q)
    peers={k:v[q]for k,v in ref.items()}
    peers['graph']=x.offers[x.lead][:,:10]
    peers['cp']=x.offers['cp'][:,:10]
    if 'wide'in x.offers:peers['registry']=x.offers['wide'][:,:10]
    for v in peers.values():checkorder(v,roster()['eligible'])
    return peers,x.receipt
def issue_unary(tag,labels):
    d,x,refs=inputs(labels);profiles,receipt=query_scope(d.q)
    prior=ledger();tests=d.keys%P
    response=x['response_strict']
    active={};observed={}
    for source,leaders in profiles.items():
        checkorder(leaders,d.axis);panel=leaders[d.row]
        observed[source]=sig(leaders)
        v=weights_for(prior.cp,tests,panel)
        w=weights_for(prior.w,tests,panel)
        allow=(v.n>=2)&(w.n>=2)&v.valid
        ensemble=NS(n=np.minimum(v.n,w.n),m=np.minimum(v.m,w.m),order=v.order,valid=v.valid)
        assert not np.any(allow&~v.valid)
        for model in labels:
            for size in [3,10]:
                rules=apply(x[model],response,v,size)
                if model!='common':rules={k:val for k,val in rules.items()if k in ('chosen','any')}
                for k,a in rules.items():
                    if k=='chosen'and size!=3:continue
                    active['__'.join((source,model,k+str(size)))]=a
            for k,a in apply(x[model],response,ensemble,3).items():
                if k in ('chosen','any','paired'):active['__'.join((source,model,'double_'+k))]=a
    for k,v in x.items():
        active[k]=v
    active['blend']=.5*(x['common']+response)
    a,b,t,u=pair_index(d)
    y=np.column_stack(list(active.values())).astype('f')
    assert np.isfinite(y).all()
    target=DEST/(tag+'.npz')
    npz(target,logit=y,keys=d.keys,arms=np.asarray(list(active)))
    report(target.with_suffix('.json'),dict(address=d.doc,packet=sha(target),implementation=sha(Path(__file__)),
        creator=sha(HERE/'preference_issue22.py'),inputs=refs,roster=observed,original=receipt,
        historical=prior.digest,pairs=sha(HERE/'preference_gate22.py'),count=len(active),score=sig(y)))
    log('unary',len(y),len(active))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('models',nargs='+')
    a=p.parse_args();issue_unary(a.tag,a.models)
