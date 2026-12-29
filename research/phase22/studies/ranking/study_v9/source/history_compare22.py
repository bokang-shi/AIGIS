"""Compare the strongest historical controls and two-branch extensions.

All scores must already have been issued before using this evaluator. The
omit-one-role analysis assesses sensitivity to selecting the score operator
on development examples. It cannot undo previous design choices made after
reviewing the complete benchmark. Selection uses no compound identifiers.
"""
from preference_compare22 import *
from history_controls22 import CONTROL,protocol
def metric(h,d,r,mask,kind):
    if kind=='within':
        ok=mask[r.q];a=r.left[ok];b=r.right[ok]
        _,idx,count=np.unique(r.q[ok],return_inverse=True,return_counts=True)
        w=.5/(count[idx]*len(count))
        return lambda x:.5+(np.sign(x[a]-x[b])*w).sum()
    active=mask[d.keys//P]
    if kind=='mixed':active&=h.mix[d.keys//P]
    y=np.isin(d.keys[active],h.acc[0])
    return lambda x:auc(x[active],y)[0]
def select(kind,modes,d,h,r):
    winners={}
    for j in range(-1,4):
        keep=np.ones(FULL,bool)if j<0 else h.fold!=j
        evaluate=metric(h,d,r,keep,kind)
        winners[str(j)]={tag:max(sorted(cases),key=lambda key:evaluate(cases[key]))for tag,cases in modes.items()}
    chosen={};q=d.keys//P
    for tag,cases in modes.items():
        chosen[tag]=cases[winners['-1'][tag]]
        held=np.empty(len(q),'f8')
        for j in range(4):
            ix=h.fold[q]==j
            held[ix]=cases[winners[str(j)][tag]][ix]
        chosen['exclude_role_'+tag]=held
    return winners,chosen
def inspect(legacy,new,output):
    d,raw,refs=subject(legacy,True)
    p=CONTROL/(new+'.json');x=file(p)
    assert x['operator']==protocol()and x['queries']==d.doc
    z=read(check(p.with_suffix('.npz'),x['file']));eq(z['keys'],d.keys)
    assert x['values']==sig(z['values'])
    h=Audit();r=links(h,d)
    gr=h.groups[d.q];role=h.fold[d.q]
    assert np.all((role>=0)&(role<4))
    assert len(np.unique(gr))==len(np.unique(gr*4+role))
    record={}
    for key in ('ind','joint'):
        rows={str(k)[len(key)+2:]:v.astype('f8')for k,v in zip(z['names'],z['values'].T)if str(k).startswith(key+'__')}
        ignore='joint'if key=='ind'else'ind'
        previous={k:t for k,t in raw.items()if not k.startswith((ignore+'__','original_'+ignore+'__'))}
        assert len(rows)==225
        for kind in ['within','mixed','overall']:
            winners,cases=select(kind,dict(previous=previous,current=rows),d,h,r)
            cases['prior_sign']=rows['prior__primary']
            cases['fixed_mean']=rows['mean__primary']
            cases['graph']=rows['history__primary']
            cases['ranked']=previous[key+'__ranked']
            mask=h.mix if kind=='mixed'else np.ones(FULL,bool)
            value=paired_scores(cases,h,d,r,mask,'current',True)
            held=paired_scores(cases,h,d,r,mask,'exclude_role_current')
            ref='shift'if kind=='within'else'change'
            field='concordance'if kind=='within'else'auroc'
            strata={}
            for j in range(4):
                score=metric(h,d,r,mask&(h.fold==j),kind)
                strata[str(j)]={name:score(v)for name,v in cases.items()}
            screen={name:paired_scores(cases,h,d,r,mask&select_,'current')for name,select_ in
                   [('distant',h.sim<.4),('rest',~np.isin(h.groups,[7,10,20,21,33]))]}
            record[key+'_'+kind]=dict(winners=winners,selected=value,sensitivity=held,roles=strata,strata=screen)
            print(key,kind,winners['-1'])
            for data,baseline in [(value,'previous'),(held,'exclude_role_previous')]:
                estimates=data['scores']
                gap=estimates[baseline][ref]
                print(data['primary'],round(estimates[data['primary']][field],6),round(estimates[baseline][field],6),
                  *[round(gap[v],6)for v in ('delta','lo','hi','minusthree')])
    report(CONTROL/(output+'.json'),dict(reference=refs,file=sha(p),script=sha(Path(__file__)),evaluator=sha(HERE/'preference_compare22.py'),
           bank=BANK,series=len(np.unique(gr)),receipt=d.doc,results=record))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('legacy');a.add_argument('issue');a.add_argument('tag')
    v=a.parse_args();inspect(v.legacy,v.issue,v.tag)
