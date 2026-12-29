"""Evaluate indicated assay addresses after complete order-independent issuance.

The exact same scoring operator is used on the complete ten-item menus and
the larger collection of experimental addresses. Where both are present,
all signs, the two historical decisions and the pooled score are checked.
This module can read unsigned addresses only.
"""
from history_controls22 import *
from preference_compare22 import prior
from preference_issue22 import inputs
def issue(source,label):
    m,document=data(source)
    d,x,ref=inputs(['common']);eq(d.q,m.q)
    raw,legacy=prior(d)
    v=dict(graph=x['common'],reply=x['response_strict'],none_sign=raw['none_prior_sign'],
       combined_sign=raw['combined_prior_sign'],response_sign=raw['response_prior_sign'],
       none_survey=raw['none_prior_coverage'])
    target=d.keys%P;row=d.row
    eq(d.q[row],d.keys//P)
    c=ledger()
    cache={};ids={};coverage={}
    for k,z in m.prepared.items():
        slot=z.order[row]
        public=slot==target[:,None]
        rank=np.where(public.any(1),public.argmax(1)+1,11)
        both=request(c,slot,target)
        responses=score(v,both)
        a,b=np.nonzero(public)
        for key,t in responses.items():
            check0=z.scores[key][row[a],b]
            expected=t[a].astype('f')
            eq(check0,expected)
            for rule,value in scales(rank,t).items():
                cache[k+'__'+key+'__'+rule]=value.astype('f')
        ids[k]=sig(rank);coverage[k]=int(len(a))
    f=CONTROL/(label+'.npz')
    matrix=np.column_stack(list(cache.values()))
    assert np.isfinite(matrix).all()
    npz(f,keys=d.keys,names=np.asarray(list(cache)),values=matrix)
    report(f.with_suffix('.json'),dict(script=sha(Path(__file__)),full=document,history=c.digest,
        operator=protocol(),prior=legacy,reference=ref,queries=d.doc,ranks=ids,overlaps=coverage,
        values=sig(matrix),file=sha(f),count=matrix.shape[1]))
    log('assays',matrix.shape,coverage,f.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('target')
    a=p.parse_args();issue(a.source,a.target)
