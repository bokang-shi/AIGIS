"""Measure the two sealed regenerated technical branches, keeping all denominators explicit."""
import sys
import numpy as np
import admit20 as c
import paired_assess20 as e

HOME=c.STORE/'fresh_comparison_A'
COMPOSE='d0ef99ac321bb0b05def64c6a67aeb2d146a39350ad18be770d0f663a008a26c'
def review(stamp):
    card=c.note(HOME/'orders.json',stamp)
    assert not card['labels']
    full=c.read(c.pin(HOME/'orders.npz',card['orders']))
    assert {k:c.sig(v)for k,v in full.items()}==card['fields']
    q=full.pop('q');use=full.pop('selected')
    prior=c.STORE/'compose_set_A'
    h=c.note(prior/'orders.json',COMPOSE)
    z=c.read(c.pin(prior/'orders.npz',h['scores']),'q','unchanged','corroborated','corroborated__fused__probability')
    a=np.searchsorted(z['q'],q)
    c.eq(q,z['q'][a])
    master=c.anchor()['registered_dominance'][q]
    c.eq(master,z['unchanged'][a])
    bank=e.bank()
    assert np.all(bank.fold[q]==0)and len(q)==4581 and 15874 not in q
    full.update(archived=master,archived_agreement=z['corroborated'][a],archived_combined=z['corroborated__fused__probability'][a])
    metrics={k:e.values(bank,q,labels) for k,labels in full.items()}
    def pair(method,ref):
        r=e.compare(bank,q,metrics[method],metrics[ref],method,ref,'block0')
        if method.endswith('__agreement_fused'):
            c.log('FRESH RELATIVE',method,ref,*[round(r[k],7)for k in
                ('ap','ap_delta','ap_low','ap_high','without_one','without_ten')],
                int(r['active_delta']),int(r['weak_delta']),int(r['first_delta']))
        return r
    baseline=[pair('archived_agreement','archived'),pair('archived_combined','archived')]
    rivals=[];sensitivity=[]
    for label in ('nFullStack','nFullPrior'):
        first=label+'__initial'
        for n in full:
            if n.startswith(label+'__'):baseline.append(pair(n,first))
        combined=label+'__agreement_fused'
        for key in ('agreement','agreement_source','agreement_decoy','support_fused','initial_fused','placebo_fused'):
            rivals.append(pair(combined,label+'__'+key))
        for a1,b1 in ((first,'archived'),(combined,'archived_combined')):sensitivity.append(pair(a1,b1))
    for name in ('initial','agreement','agreement_fused'):
        sensitivity.append(pair('nFullStack__'+name,'nFullPrior__'+name))
    digests={key:e.table(HOME/(key+'.tsv'),rows)for key,rows in
             [('methods',baseline),('controls',rivals),('discrepancy',sensitivity)]}
    m=c.save(HOME/'measured.json',dict(orders=stamp,bank=e.MAIN,archived=COMPOSE,scope='block 0, eligible only',
        source=c.code(('fresh_review20.py','paired_assess20.py')),tables=digests,
        held=len(q),positive=int(np.sum(bank.n[q]>0)),omitted=int((~use).sum())))
    c.log('MEASURED FRESH',m)
if __name__=='__main__':review(sys.argv[1])
