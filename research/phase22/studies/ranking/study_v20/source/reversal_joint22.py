"""Conditional direction across ligands for the same unordered receptors.

For each receptor pair with observations in both directions, compare the
signed margin between two different compounds with opposite active targets.
Any fixed receptor-prior function alone earns one half. Report paired
differences with receptor-pair clustering and a deletion range over all
pairs involving each individual receptor. Separately restrict comparisons
to different chemical groups and omit all KIT-positive groups.
"""
from extended_blindread22 import *
from scipy.special import stdtrit

def assess(h,pair,scores,mask,min_count,between,reference):
    u,v=pair.active,pair.negative
    key=np.minimum(u,v).astype('i8')*P+np.maximum(u,v)
    y=u<v
    valid=np.intersect1d(key[y&mask],key[(~y)&mask])
    q=pair.query
    molecules=[];proteins=[];size=[];prediction=[]
    groups=h.groups[q];methods=list(scores)
    field=np.column_stack([a[pair.left]-a[pair.right]for a in scores.values()])
    for k in valid:
        positive=np.flatnonzero((key==k)&y&mask);negative=np.flatnonzero((key==k)&~y&mask)
        if min(len(positive),len(negative))<min_count:continue
        a=np.repeat(positive,len(negative));b=np.tile(negative,len(positive))
        assert (q[a]!=q[b]).all()
        if between:
            choose=groups[a]!=groups[b]
            if not choose.any():continue
            a=a[choose];b=b[choose]
        # The second direction inverts target orientation. A positive sum
        # indicates that the margin distinguishes the two molecules.
        diff=field[a]+field[b]
        val=(diff>0)+.5*(diff==0)
        prediction.append(val.mean(0))
        size.append(len(a));molecules.extend(q[np.union1d(a,b)])
        proteins.append(divmod(int(k),P))
    if len(size)<2:return {}
    pairs=np.asarray(proteins)
    e=np.unique(pairs)
    q=np.unique(molecules);table=np.vstack(prediction)
    assert table.shape==(len(size),len(scores))
    delta=table[:,methods.index(reference),None]-table
    weighted=np.average(table,axis=0,weights=size)
    effect=delta.mean(0)
    uncertainty=stdtrit(len(size)-1,.975)*delta.std(0,ddof=1)/np.sqrt(len(size))
    masked=np.vstack([delta[(pairs!=t).all(1)].mean(0)for t in e if (pairs!=t).all(1).any()])
    diagnostics={}
    for j,k in enumerate(methods):
        diagnostics[k]=dict(mean=table[:,j].mean(),pooled=weighted[j],first=effect[j],
            lo=effect[j]-uncertainty[j],hi=effect[j]+uncertainty[j],
            wins=int((delta[:,j]>0).sum()),losses=int((delta[:,j]<0).sum()),
            remove_min=masked[:,j].min(),remove_max=masked[:,j].max())
    return dict(n=len(q),chemistry=len(np.unique(h.groups[q])),proteins=len(e),pairs=len(size),
        comparisons=int(sum(size)),pair_indices=sig(pairs),votes=sig(table),table=diagnostics)
def calculate(tag):
    methods=['common','paired','conditional','chemical','reassigned','transfer','documented','documented_chemical']
    ref='paired'
    if tag=='contrast':
        methods+=['contrast_aligned','contrast_permuted','contrast_omitted'];ref='contrast_aligned_primary'
    d=questions();h=Audit();ledger,claims=scored(methods,d)
    choices=['paired','common','paired_joint','common_joint','conditional','pair_strict',
         'pair_strict_px','chemical','reassigned','transfer_joint','documented_joint','documented_chemical_joint']
    if tag=='contrast':
        for model in methods[-3:]:
            x=read(TESTS/(model+'.npz'))['values'].astype('f8')
            name=model+'_primary';ledger[name]=x[:,2]+.40*x[:,6];choices.append(name)
    x={i:ledger[i]for i in [ref,*choices]}
    x['combined']=.5*(x['paired']+x['common_joint'])
    x['committee']=.45*x['paired']+.35*x['common_joint']+.20*x['pair_strict']
    if tag=='contrast':x['extended']=.5*x['combined']+.5*x[ref]
    p,markers,known,present=comparisons(h,d,x)
    overall=paired_within(h,p,markers,x)
    diagnostics={}
    for subset in ['all','no_kit']:
        for cutoff in (1,3,10):
            for different in (True,False):
                name=subset+'_'+str(cutoff)+'_'+('across'if different else 'either')
                diagnostics[name]=assess(h,p,x,markers[subset],cutoff,different,ref)
    checked=file(TESTS/'assessment/supportF.json')
    for key in ('1','3','10'):
        z=diagnostics['all_'+key+'_either'];sum0=checked['reversals'][key]
        assert z['pairs']==sum0['target_pairs']and z['comparisons']==sum0['comparisons']
        for name in set(sum0['scores']).intersection(z['table']):
            assert abs(z['table'][name]['mean']-sum0['scores'][name]['pair_mean'])<1.e-12
    target=TESTS/'assessment'/('orientation_'+tag+'.json')
    assert not target.exists()
    report(target,dict(registry=claims,question=d.doc,input=BANK,static='A ligand-invariant prior scores 0.5',
          source=sha(Path(__file__)),reference=ref,overall=overall,diagnostic=diagnostics))
    print('signed',sha(target))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',choices=['paired','contrast'])
    calculate(p.parse_args().study)
