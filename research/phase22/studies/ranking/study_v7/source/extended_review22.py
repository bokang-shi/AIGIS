"""Match old forecasts and historical response specialists on one receiver roster."""
from extended_specialists22 import *
from extended_eval22 import issue,branch
from fusion_read22 import data as fitted
import argparse
def ledger0():
    p=SCOPE/'replies.json';d=file(p);x=SCOPE/'questions.json'
    check(HERE/'extended_specialists22.py',d['code'])
    check(HERE/'portable/signed_tail22.py',d['model'])
    check(x,d['questions'])
    available=read(check(p.with_suffix('.npz'),d['blocks']))
    for k,y in available.items():assert sig(y)==d['methods'][k]['output']
    return available,d,sha(p)
def competition(inputs,name):
    h=Audit();m=opportunities(h);pair=m.pairs
    issued,meta,invoice=ledger0()
    eq(read(check(SCOPE/'questions.npz',file(SCOPE/'questions.json')['payload']))['address'],m.address)
    ranks={};origins={'specialists':invoice};calibration={}
    def insert(key,x,locator='sign'):
        ids,values=panel(x)
        eq(ids,m.ids);eq(x.q,m.q)
        left=values[pair.row,pair.left].astype('f8')
        right=values[pair.row,pair.right].astype('f8')
        dx=left-right
        ranks[key+'_sign']=dx[:,2]
        ranks[key+'_potency']=dx[:,3]
        ranks[key+'_joint']=dx[:,2]+.50*dx[:,3]
        calibration[key]=dict(terms=sig(values),differences=sig(dx))
    for jargon in inputs:
        source=issue(jargon)
        origins[jargon]=source.seal
        insert(jargon,branch(source,'cp'))
        if source.spec['policy']!='core':insert(jargon+'_wide',branch(source,'wide'))
    for model,epoch in [('discovered',32),('aligned',24),('biological',24),('none',24)]:
        x=contact(model,epoch);insert('contact_'+model,x);origins['contact_'+model]=x.stamp
    for model in ('no_bitset','solo_chemistry','message_only'):
        x=graph(model,19);insert('graph_'+model,x);origins['graph_'+model]=x.stamp
    axis=np.where(pair.active<pair.negative,1.,-1.)
    issued['ensemble']=sum(issued[k].astype('f8')for k in issued)/len(issued)
    restore=np.argsort(m.index)
    for checkpoint,raw in issued.items():
        for j,column in enumerate(meta['columns']):
            ranks['pair_'+checkpoint+'_'+column]=raw[restore,j]*axis
    # Compatible individual predictions from the issued native score cache.
    families=('combined','biological','none','reassigned')
    x=fitted(families);eq(x.q,m.q)
    for k in families:
        fields=x.scores[k]
        assert fields.shape==(len(m.q),128,4)
        addresses,_=panel(NS(q=m.q,window=x.ids,controls=fields))
        eq(addresses,m.ids)
        _,columns=panel(NS(q=m.q,window=x.ids,controls=fields))
        ranks['adapt_'+k+'_sign']=columns[pair.row,pair.left,2]-columns[pair.row,pair.right,2]
    reference=next(iter(ranks))
    cases=conditions(h,m.q,pair)
    z=h.acc[0]
    omit=h.groups[z[(z%P==563)&(z<N*P)]//P]
    cases['no_kit']=~np.isin(h.groups[pair.query],omit)
    cases['abundant_weak']=h.support[pair.negative]=='501+'
    cases['abundant_both']=cases['abundant_weak']&(h.support[pair.active]=='501+')
    all_={}
    for title,mask in cases.items():
        if not mask.any():continue
        u,j,count=np.unique(pair.query[mask],return_inverse=True,return_counts=True)
        def balanced(y):
            choice=(y[mask]>0).astype('f8')+.5*(y[mask]==0)
            return np.bincount(j,weights=choice)/count
        score={k:balanced(v)for k,v in ranks.items()}
        effects={k:dict(score=y.mean(),**paired(score[reference]-y,h.groups[u]))for k,y in score.items()}
        all_[title]=dict(queries=len(u),pairs=int(mask.sum()),groups=len(np.unique(h.groups[u])),result=effects)
        if title in ('all','novel','no_kit'):
            print(title,reference,round(score[reference].mean(),6))
            keys=['contact_discovered_joint','pair_ensemble_preference','adapt_combined_sign',
                   *sorted((k for k in ranks if k.startswith('pair_')),key=lambda k:-score[k].mean())[:1]]
            for k in keys:print(k,*[round(effects[k][f],6)for f in ('score','delta','lo','hi','minusthree')])
    report(SCOPE/(name+'.json'),dict(source=sha(Path(__file__)),sources=origins,addresses=sig(m.address),
       models=calibration,reference=reference,comparisons=all_,
       fixed=sha(ARCHIVE/'fusion1/book.json'),frozen=INDEP,bank=BANK))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('arms',nargs='+')
    args=p.parse_args();competition(args.arms,args.name)
