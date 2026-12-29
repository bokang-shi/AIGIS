"""Second axis of selectivity, holding the receptor fixed across molecules.

For each receptor, form pairs between active and weak assays of different
molecules. Distinct-group pairs additionally require different chemical
series. A static receptor-only score ties each such opposition. Use
per-receptor macro means, and jackknife on both receptor units and
chemical groups. These two dependence checks are reported separately.
"""
from extended_blindread22 import *
from scipy.special import stdtrit

def assess(d,h,y,values,reference):
    q=d.keys//P;t=d.keys%P
    assert len(np.unique(d.keys))==len(q)
    categories,groups=np.unique(h.groups[q],return_inverse=True);groups=groups.ravel()
    g=len(categories);methods=list(values)
    z=np.column_stack(list(values.values()))
    include=np.intersect1d(t[y],t[~y])
    assert len(include)==408
    rosters=[]
    for target in include:
        i=np.flatnonzero((t==target)&y);j=np.flatnonzero((t==target)&~y)
        a=np.repeat(i,len(j));b=np.tile(j,len(i))
        assert np.all(q[a]!=q[b])
        keep=groups[a]!=groups[b]
        scores=(z[a]>z[b])+.5*(z[a]==z[b])
        distinct=scores[keep]
        if len(distinct)==0:continue
        first=groups[a[keep]];second=groups[b[keep]]
        n=np.bincount(first,minlength=g)+np.bincount(second,minlength=g)
        seen=min(len(np.unique(groups[i])),len(np.unique(groups[j])))
        total=distinct.sum(0)
        record=dict(protein=target,pairs=len(a),distinct=len(first),measured=len(i)+len(j),
            groups=seen,mol=np.unique(q[np.r_[i,j]]),ordinary=scores.mean(0),macro=distinct.mean(0),
            enough=np.max(n)<len(first),used=n>0,removed=None)
        if record['enough']:
            mass=np.column_stack([np.bincount(first,weights=v,minlength=g)+np.bincount(
                      second,weights=v,minlength=g)for v in distinct.T])
            record['removed']=(total[None,:]-mass)/(len(first)-n)[:,None]
        rosters.append(NS(**record))
    def cohort(active):
        m=len(active)
        if m<2:return {}
        means=np.stack([v.macro for v in active])
        raw=np.stack([v.ordinary for v in active])
        ix=methods.index(reference);diff=means[:,ix,None]-means
        effect=diff.mean(0);uncert=stdtrit(m-1,.975)*diff.std(0,ddof=1)/np.sqrt(m)
        comparisons=np.array([v.distinct for v in active])
        weighted=np.average(means,axis=0,weights=comparisons)
        labels=np.logical_or.reduce([v.used for v in active])
        measurements=sum(v.measured for v in active)
        use=bool(all(v.enough for v in active))
        if use:
            omitted=sum(v.removed[labels]for v in active)/m
            contrast=omitted[:,ix,None]-omitted
            shift=contrast-contrast.mean(0)
            penalty=stdtrit(len(contrast)-1,.975)*np.linalg.norm(shift,axis=0)*np.sqrt((len(contrast)-1)/len(contrast))
        meta=dict(receptors=m,pairs=int(comparisons.sum()),families=int(len(np.unique(h.family[[v.protein for v in active]]))),
             measured=measurements,queries=len(np.unique(np.concatenate([v.mol for v in active]))),
             roster=sig(np.asarray([v.protein for v in active])),groups=labels.sum(),same_receptor=True,
             scores=sig(means),jackknife_available=use,results={})
        for j,name in enumerate(methods):
            row=dict(macro=means[:,j].mean(),all_pairs_same_receptors=raw[:,j].mean(),
               weighted=weighted[j],delta=effect[j],lo=effect[j]-uncert[j],hi=effect[j]+uncert[j],
               improved=(diff[:,j]>0).sum(),declined=(diff[:,j]<0).sum())
            if use:
                row.update(chem_lo=effect[j]-penalty[j],chem_hi=effect[j]+penalty[j],
                    omit_low=contrast[:,j].min(),omit_high=contrast[:,j].max())
            meta['results'][name]=row
        return meta
    table={}
    for count in (1,2,3,5,10):
        table['minimum_'+str(count)]=cohort([v for v in rosters if v.groups>=count])
    table['stable']=cohort([v for v in rosters if v.enough and v.groups>=2])
    table['kinase']=cohort([v for v in rosters if v.enough and h.family[v.protein]=='Kinase'])
    table['nonkinase']=cohort([v for v in rosters if v.enough and h.family[v.protein]!='Kinase'])
    return table
def run_mode(mode):
    h=Audit();d=questions()
    methods=['common','paired','conditional','chemical','reassigned','documented','documented_chemical']
    if mode=='final':methods+=['contrast_aligned','contrast_permuted','contrast_omitted']
    bank,receipts=scored(methods,d)
    y=np.isin(d.keys,h.acc[0]);assert np.all(y^np.isin(d.keys,h.acc[1]))
    used={k:bank[k]for k in ('paired','paired_joint','common_joint','common','conditional_joint',
          'conditional','chemical_joint','reassigned_joint','pair_strict','documented_joint','documented_chemical_joint')}
    reference='paired'
    if mode=='final':
        for k in methods[-3:]:
            audit=TESTS/(k+'_entry.json')
            v=file(audit);check(HERE/'conditioned_entry22.py',v['wrapper'])
            check(TESTS/(k+'_reader.json'),v['evidence'])
            used[k]=bank[k]+.4*bank[k+'_px']
            receipts[k+'_entry']=sha(audit)
        reference='contrast_aligned'
    panels=assess(d,h,y,used,reference)
    path=TESTS/'assessment'/('fixed_'+mode+'.json')
    assert not path.exists()
    report(path,dict(receipts=receipts,input=d.doc,source=sha(Path(__file__)),methods=list(used),
           polarity='Reference minus comparator. Equal receptor weight, different chemical groups, higher better.',
           version=mode,groups='Minimum number of distinct series in both classes',data=BANK,
           reference=reference,panels=panels))
    print(sha(path))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['paired','final'])
    run_mode(p.parse_args().mode)
