"""Cross-series robustness using the same two frozen sign heads.

Apply molecular screens only during retrospective assessment. A missing
Murcko scaffold is excluded from every new-scaffold definition. The most
conservative condition excludes an entire chemical group if any eligible
member lacks a scaffold or shares it with any represented historical key.
"""
from extended_blindread22 import *
from reversal_joint22 import assess
from scipy.special import stdtrit
ROOT0=TESTS/'assessment'
REF='572a40c80d2c1567c406ca3643f627b5d0d610cf233ab801ae2166da2686fb47'
FIX='1cd4e4db0e5c0807cdd3acee6d6c15878b2bf0fb1d7a6c27d6ba7944da40442e'
REV='a5388049c28f4197cee7ded4d5d239689eedec593b01079455d9ee0c781ebf53'
def fixed(y,keep,groups,t,v,n):
    positive=np.flatnonzero(y&keep);negative=np.flatnonzero(~y&keep)
    table=[];sizes=[];proteins=[]
    for target in np.intersect1d(t[positive],t[negative]):
        i=positive[t[positive]==target];j=negative[t[negative]==target]
        if min(len(np.unique(groups[i])),len(np.unique(groups[j])))<n:continue
        r,c=np.nonzero(groups[i,None]!=groups[j])
        if not len(r):continue
        delta=v[i[r]]-v[j[c]]
        table.append(((delta>0)+.5*(delta==0)).mean(0))
        sizes.append(len(r));proteins.append(int(target))
    z=np.stack(table);m=len(z);d=z[:,0]-z[:,1]
    ci=stdtrit(m-1,.975)*d.std(ddof=1)/np.sqrt(m)
    return dict(n=m,count=sum(sizes),model=z[:,0].mean(),strict=z[:,1].mean(),delta=d.mean(),
          lo=d.mean()-ci,hi=d.mean()+ci,ids=sig(np.asarray(proteins)),higher=(d>0).sum(),lower=(d<0).sum())
def compare():
    panel=file(check(ROOT0/'series.json',REF));check(HERE/'specific_series22.py',panel['source'])
    z=read(check(ROOT0/'series.npz',panel['mask']))
    h=Audit();d=questions();eq(z.pop('q'),d.q)
    for k,v in z.items():assert sig(v)==panel['keys'][k]
    full=file(check(ROOT0/'fixed_paired.json',FIX))
    reversal=file(check(ROOT0/'orientation_paired.json',REV))
    history,receipts=scored(['paired'],d)
    assert all(full['receipts'][k]==reversal['registry'][k]==u for k,u in receipts.items())
    scores={k:history[k]for k in ('paired','pair_strict')}
    pairs,masks,y,_=comparisons(h,d,scores)
    x=np.column_stack(list(scores.values()))
    q=d.keys//P;t=d.keys%P
    conditions=dict(original=np.ones(len(d.q),bool),**{k:z[k]for k in ('strict','combined','combined_whole','broad','broad_whole')})
    table={};screens={}
    for name,selected in conditions.items():
        mask=selected[d.row];on=selected[pairs.row]
        assert (h.groups[q[mask]]>=0).all()
        yes=paired_within(h,pairs,dict(primary=on),scores)['primary']
        f={str(n):fixed(y,mask,h.groups[q],t,x,n)for n in (1,3)}
        r={key:assess(h,pairs,scores,on,1,diff,'paired')
           for key,diff in [('any',False),('across',True)]}
        screens[name]=dict(fixed=f,orientation=r,mixed=yes,queries=selected.sum(),groups=len(np.unique(h.groups[d.q[selected]])))
    for n in (1,3):
        original=screens['original']['fixed'][str(n)]
        known=full['panels']['minimum_'+str(n)]
        assert original['n']==known['receptors']and original['count']==known['pairs']
        for metric,model in [('model','paired'),('strict','pair_strict')]:
            assert abs(original[metric]-known['results'][model]['macro'])<1.e-12
    for key,raw in [('any','all_1_either'),('across','all_1_across')]:
        a=screens['original']['orientation'][key];b=reversal['diagnostic'][raw]
        assert a['pairs']==b['pairs']and a['comparisons']==b['comparisons']
        for name in scores:assert a['table'][name]==b['table'][name]
    doc=ROOT0/'sensitivity.json';assert not doc.exists()
    report(doc,dict(source=sha(Path(__file__)),input=d.doc,exposure=REF,comparison=REV,role=FIX,panels=screens))
    print(sha(doc))
if __name__=='__main__':compare()
