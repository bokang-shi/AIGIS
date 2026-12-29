"""Exposure decomposition on sealed development preferences.

All scores are immutable. The ChEMBL 34 reconstruction is used only in this
analysis, never as training evidence, a routing rule or a selection input.
An association here is a proxy. Exact PPB training membership is unknown.
"""
import argparse,json,sys,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import six19 as h
from review19 import table,ste

PINS={'assays':h.DESC,'metadata':'5bff356ed919c768a34ffbae17709ecbb261170ffce367b4e3a49cf0d4075e7b',
 'proteins':'dce5b61530b73d5071169e81774378772c1644582e75cb541a3760a8f444f772',
 'reports':'747daf37c580315c6788dc733d359b70d2bc8c3cbc05446cce363e650f49f019',
 'policies':'e79716b89efd6304e22975b12248c28cbb7fe5b612a2be0107d67e435601cc94'}
def opened(paths,name,fields):
    path=getattr(paths,name)
    assert h.sha(path)==PINS[name]
    with np.load(path,allow_pickle=False)as v:
        return SimpleNamespace(**{k:v[k]for k in (fields or v.files)})

def classify(paths,d):
    p=opened(paths,'proteins',['chembl_target_id']).chembl_target_id
    assert len(np.unique(p))==len(p)==2637
    ids=opened(paths,'metadata',['query_key','q','rows'])
    np.testing.assert_array_equal(ids.q,d.sample)
    np.testing.assert_array_equal(ids.rows,d.rows)
    assert ids.query_key.shape==(3607,2)
    assert np.unique(d.sample).size==1329
    key=ids.query_key[d.sample]
    table0=opened(paths,'reports',['key','q','t','ids'])
    assert len(table0.ids)==7546 and len(table0.q)==2467948
    index={code:i for i,code in enumerate(p)}
    axis=np.array([index.get(t,-1)for t in table0.ids],dtype='i8')
    # Join only on the connectivity of the submitted molecule or its parent.
    # Project the frozen human receptor IDs without equating family members.
    lookup=np.unique(key[key!=b''])
    ref=table0.key
    where=np.searchsorted(lookup,ref)
    where[lookup[where.clip(max=len(lookup)-1)]!=ref]=-1
    source=where[table0.q]
    target=axis[table0.t]
    support=(source>=0)&(target>=0)
    together=np.unique(source[support]*2637+target[support])
    table_idx=np.searchsorted(lookup,key)
    table_idx[key==b'']=-1
    def found(address):
        return np.isin(table_idx*2637+address[:,None],together).any(1)
    a=found(d.left);b=found(d.right)
    present=np.isin(table_idx,source[support]).any(1)
    assert (present|~(a|b)).all() and (d.left<d.right).all()
    active=np.where(d.label>0,a,b)
    weak=np.where(d.label>0,b,a)
    return active,weak,present

def masks(d,active,weak,any_prior):
    m=active|weak
    return dict(all=np.ones(len(m),bool),neither=~m,either=m,listed_active=active,
       listed_weak=weak,only_active=active&~weak,only_weak=weak&~active,both_listed=active&weak,
       active_unlisted=~active,other_receptor=any_prior&~m,no_receptor=~any_prior,
       neither_high_support=~m&(d.nearest>=.40),neither_lower_support=~m&(d.nearest<.40),
       neither_kinase=~m&d.kind_kinase.astype(bool),neither_gpcr=~m&d.kind_gpcr.astype(bool))

def stats(d,metric,arr,masks,controls):
    choice=metric=='choice'
    x,y=(d.i,None)if choice else (d.a,d.b)
    k=d.doc[x]
    axis=d.panel if choice else d.group
    fixed=(d.w if choice else d.sw).astype('d')
    pairs=d.left[x].astype('i8')*2637+d.right[x]
    scored=[];effects=[];per_arm=[];pieces=[]
    for name,t in masks.items():
        allowed=t[x] if choice else t[x]&t[y]
        if not allowed.any():continue
        ix=x[allowed]
        arms=d.doc[ix]
        level,counts=np.unique(arms,return_counts=True)
        unit,inverse,n=np.unique(axis[ix],return_inverse=True,return_counts=True)
        inv=inverse.ravel()
        # Renormalise independently within every retained screen and panel
        # (or receptor pair within screen). Report any missing screens.
        w=h.weights(d,ix,rev=not choice)
        weight=np.bincount(arms,weights=w,minlength=7)
        np.testing.assert_allclose(weight[level],1./len(level))
        desc=dict(scope=name,metric=metric,n=len(ix),blocks=len(unit),screens=len(level),
           m1=int(np.unique(d.identity[ix] if choice else np.r_[d.identity[ix],d.identity[y[allowed]]]).size),
           pairs=int(np.unique(pairs[allowed]).size),mass=float(fixed[allowed].sum()))
        for rule,data in arr.items():
            values=data[allowed]
            point=float(w@values)
            means=np.bincount(arms,weights=w*values,minlength=7)*len(level)
            scored.append(dict(**desc,policy=rule,score=point,micro=values.mean(),
                               fixed_contribution=fixed[allowed]@values))
            if name in ('all','neither','either','only_active','active_unlisted','no_receptor','other_receptor'):
                for arm,j in zip(level,counts):
                    hit=arms==arm
                    per_arm.append(dict(scope=name,metric=metric,policy=rule,arm=int(arm),n=int(j),
                      blocks=np.unique(axis[ix[hit]]).size,score=means[arm],micro=values[hit].mean(),
                      fixed_mass=float(fixed[allowed][hit].sum())))
            if rule in controls:continue
            for ctrl in controls:
                dif=values-arr[ctrl][allowed]
                val=w@dif
                by=np.bincount(arms,weights=w*dif,minlength=7)*len(level)
                if choice:
                    row=ix
                    contribution=w*(dif-by[arms])
                else:
                    bar=np.bincount(inv,weights=dif)/n
                    row=np.r_[ix,y[allowed]]
                    contribution=np.tile(w*(dif-bar[inv]),2)
                std=[ste(q[row],contribution)for q in (d.identity,d.scaffold)]
                std.append(ste(pairs[allowed],w*(dif-by[arms])))
                half=1.96*max(std)
                support=np.unique(d.scaffold[row]).size
                if support<2 or desc['pairs']<2 or len(level)<2:half=np.nan
                drop=(len(level)*val-by[level])/(len(level)-1)if len(level)>1 else np.array([np.nan])
                effects.append(dict(scope=name,metric=metric,method=rule,control=ctrl,
                      delta=val,lo=val-half,hi=val+half,screens=len(level),
                      favourable=int((by[level]>0).sum()),min_omit=drop.min(),max_omit=drop.max(),
                      fixed_contribution=fixed[allowed]@dif))
    for rule,data in arr.items():
        if rule in controls:continue
        for ctrl in controls:
            change=data-arr[ctrl]
            neither=masks['neither']
            parts=([neither[x],masks['only_active'][x],masks['only_weak'][x],masks['both_listed'][x]]
                   if choice else [neither[x]&neither[y],neither[x]^neither[y],~neither[x]&~neither[y]])
            labels=['neither','only_active','only_weak','both_listed'] if choice else ['both_free','one_free','none_free']
            assert np.all(np.sum(parts,axis=0)==1)
            for level in range(7):
                both=(k==level)if level else (k>0)
                assert abs(sum(fixed[both&p]@change[both&p]for p in parts)-fixed[both]@change[both])<1.e-10
                for label,part in zip(labels,parts):
                    s=both&part
                    pieces.append(dict(metric=metric,method=rule,control=ctrl,arm=level,part=label,
                       n=int(s.sum()),mass=float(fixed[s].sum()),delta=fixed[s]@change[s],
                       full_delta=fixed[both]@change[both]))
    return scored,effects,per_arm,pieces

def robustness(d,fields,masks):
    """Sensitivity to the small number of unseen observations in some screens."""
    results=[]
    for j,metric in enumerate(['choice','order','both']):
        a=d.i if not j else d.a
        b=None if not j else d.b
        fixed=d.w if not j else d.sw
        unit=d.panel if not j else d.group
        pairs=d.left[a].astype('i8')*2637+d.right[a]
        for key in ['all','neither','only_active','active_unlisted','no_receptor','other_receptor']:
            scope=masks[key][a] if not j else masks[key][a]&masks[key][b]
            for how in ['pooled','original_mass','panel_balance','at_least_10_blocks','at_least_1000_rows']:
                keep=scope.copy()
                if how.startswith('at_least_'):
                    for level in range(1,7):
                        subset=scope&(d.doc[a]==level)
                        blocks=len(np.unique(unit[a[subset]]))
                        if (how.endswith('blocks') and blocks<10)or(how.endswith('rows')and subset.sum()<1000):
                            keep[d.doc[a]==level]=False
                if not keep.any():continue
                idx=a[keep]
                if how=='pooled':
                    w=np.full(len(idx),1./len(idx))
                elif how=='original_mass':
                    w=fixed[keep]/fixed[keep].sum()
                elif how=='panel_balance':
                    w=h.unit(unit[idx])
                else:
                    w=h.weights(d,idx,rev=bool(j))
                assert (w>0).all()and abs(w.sum()-1.)<1e-6
                labels,inv=np.unique(d.doc[idx],return_inverse=True)
                inv=inv.ravel()
                mass=np.bincount(inv,weights=w)
                loc=d.identity[np.r_[idx,b[keep]]] if j else d.identity[idx]
                chemical=d.scaffold[np.r_[idx,b[keep]]] if j else d.scaffold[idx]
                for name in ['ordinary','BCP_exposure','reversal_nested','reversal_search','both_search']:
                    x=fields[name][j][keep].astype('d')
                    for ref in ['PPB3','PPB4']:
                        y=fields[ref][j][keep].astype('d')
                        delta=x-y
                        val=w@delta
                        report=np.bincount(inv,weights=w*delta)
                        # Perturb the weighted mean on the specified retained
                        # sample, preserving screen mass only for equal-screen
                        # summaries. Dependence diagnostics are non-additive.
                        centered=report[inv]/mass[inv] if how.startswith('at_least_') else val
                        inf=w*(delta-centered)
                        if j:
                            impact=np.tile(inf,2)
                        else:impact=inf
                        spreads=[ste(loc,impact),ste(chemical,impact),ste(pairs[keep],inf)]
                        width=1.96*max(spreads)
                        if len(labels)<2 or len(np.unique(chemical))<2:width=np.nan
                        omissions=(val-report)/(1.-mass) if len(labels)>1 else np.array([np.nan])
                        results.append(dict(metric=metric,scope=key,weighting=how,policy=name,reference=ref,
                           n=len(x),screens=len(labels),blocks=len(np.unique(unit[idx])),
                           identity=len(np.unique(loc)),chemical=len(np.unique(chemical)),
                           receptor_pairs=len(np.unique(pairs[keep])),a=w@x,b=w@y,delta=val,
                           lo=val-width,hi=val+width,worst_drop=omissions.min(),best_drop=omissions.max(),
                           positive=int((report>0).sum()),largest_screen=mass.max()))
    return results

def main(paths):
    dest=paths.output
    dest.mkdir(exist_ok=True,parents=True)
    d=opened(paths,'assays',[])
    controls=['PPB3','PPB4']
    s=h.source_controls(d)
    scores={k:s[k]for k in ('ordinary','BCP_exposure','PPB3','PPB4')}
    mapping={'choice_search':'explore_choice_post_16_2.0_all_0.36',
             'reversal_search':'explore_order_reverse_16_0.3_all_0.95',
             'both_search':'explore_order_edge_48_2.0_all_0.95',
             'reversal_nested':'order_mean_12'}
    pred=opened(paths,'policies',list(mapping.values()))
    scores.update({k:getattr(pred,v)for k,v in mapping.items()})
    fixed={k:h.totals(d,v,True)for k,v in scores.items()}
    assert abs(float(fixed['reversal_search'][1]@d.sw)-.846179)<1.e-6
    active,weak,prev=classify(paths,d)
    selected=masks(d,active,weak,prev)
    tables={key:[]for key in ['scores','paired','screens','parts']}
    count=[]
    for k in range(7):
        rows=d.i if not k else d.i[d.doc[d.i]==k]
        first=d.a if not k else d.a[d.doc[d.a]==k]
        second=d.b if not k else d.b[d.doc[d.a]==k]
        assert set(np.unique(d.label[rows]))=={-1.,1.}
        novelty=selected['neither']
        au=np.unique(np.c_[d.sample[rows],np.where(d.label[rows]>0,d.left[rows],d.right[rows]),active[rows]],axis=0)
        wu=np.unique(np.c_[d.sample[rows],np.where(d.label[rows]>0,d.right[rows],d.left[rows]),weak[rows]],axis=0)
        count.append(dict(screen=k,n=len(rows),samples=len(np.unique(d.sample[rows])),active=len(au),
            known_active=au[:,2].sum(),weak=len(wu),known_weak=wu[:,2].sum(),neither=int(novelty[rows].sum()),
            reversals=len(first),neither_reversals=int((novelty[first]&novelty[second]).sum())))
    for i,metric in enumerate(['choice','order','both']):
        for name,rows in zip(tables,stats(d,metric,{k:v[i].astype('d')for k,v in fixed.items()},selected,controls)):
            tables[name].extend(rows)
    tables['coverage']=count
    tables['sensitivity']=robustness(d,fixed,selected)
    fields={}
    for key,values in tables.items():
        file=dest/(key+'.tsv')
        table(file,values)
        fields[file.name]=h.sha(file)
    meta=dict(source=h.sha(Path(__file__)),inputs=PINS,methods=mapping,tables=fields,
             usage='Post-scoring development strata only. Exposure is a ChEMBL 34 reconstruction.')
    (dest/'verified.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    print('Verified',h.sha(dest/'verified.json'),len(d.i),len(d.a))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in [*PINS,'output']:parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
