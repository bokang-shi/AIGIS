"""Endpoint-aware exposure stress tests for two fixed development archives.

Every method uses its original score matrix. Exposure is an external proxy,
never a label, a ranking input or a claim of actual train membership.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import listed22 as k
import prior22 as h
from screen19 import table,write,evaluate,STUDIES
from direction22 import PINS,sha
from rdkit import Chem,rdBase
from types import SimpleNamespace

TYPE='5855c1ef7aeda66f80119b559f3b08d0ae1ee09dc03b6d473d095f320cc6f290'
SEED=28713
def masks(a):
    assert sha(a.events)==PINS['events'] and sha(a.types)==TYPE
    e=k.fields(a.events,'events')['events']
    ids=k.fields(a.types,'lookup','id')
    assert len(e)==len(ids['id'])==3566701
    unit,name=ids['lookup'].T
    standard=np.char.lower(np.char.strip(np.char.replace(name,'_',' ')))
    reverse=(unit=='%')&np.isin(standard,['residual activity','remaining activity'])
    inh=(unit=='%')&np.isin(standard,['inhibition','% inhibition','inhibition (%)'])
    assert (e['doc']==67108).sum()==62171
    assert reverse[ids['id'][e['doc']==67108]].all()
    result={'broad':np.ones(len(e),bool),'omit_gao':e['doc']!=67108,
      'omit_residual':~reverse[ids['id']],
      'potency_or_inhibition':(e['quantity']==1)|inh[ids['id']],
      'potency':e['quantity']==1,'binding_k':e['binding']==1}
    return e,result

def keys(a):
    keys=[]
    for s in k.prefix(a.ligands,'text',63869):
        mol=Chem.MolFromSmiles(str(s))
        parent=max(Chem.GetMolFrags(mol,asMols=True),key=lambda m:m.GetNumHeavyAtoms())
        keys.append([Chem.MolToInchiKey(m)[:14]for m in (mol,parent)])
    return np.array(keys,'S14')

def exposures(a,d,index):
    ids=h.opened(a,'metadata',['query_key','q','rows'])
    np.testing.assert_array_equal(ids.q,d.sample)
    np.testing.assert_array_equal(ids.rows,d.rows)
    chemical=keys(a)
    hx=ids.query_key[d.sample]
    axis=k.fields(a.proteins,'chembl_target_id')['chembl_target_id']
    report=k.fields(a.reports,'key','ids')
    labels={code:i for i,code in enumerate(axis)}
    target=np.array([labels.get(t,-1)for t in report['ids']],'i8')
    lookup=np.unique(np.concatenate([chemical.ravel(),hx.ravel()]))
    lookup=lookup[lookup!=b'']
    def code(lab):
        ix=np.searchsorted(lookup,lab)
        ix[lookup[ix.clip(max=lookup.size-1)]!=lab]=-1
        return ix
    pos=code(report['key'])
    h_id=code(hx)
    kin=code(chemical)
    assert kin.min()>=0
    e,r=masks(a)
    q=pos[e['drug']]
    t=target[e['target']]
    base=(q>=0)&(t>=0)
    slots=q*2637+t
    series=kin[:,:,None]*2637+index[None,None,:]
    for name,keep in r.items():
        selected=base&keep
        links=np.unique(slots[selected])
        # Each pair includes the assembly and the largest covalent fragment.
        match=np.isin(series,links).any(1)
        rec=np.isin(h_id,q[selected]).any(1)
        def which(v):
            return np.isin(h_id*2637+v[:,None],links).any(1)
        left,right=which(d.left),which(d.right)
        active=np.where(d.label>0,left,right)
        weak=np.where(d.label>0,right,left)
        assert (~(active|weak)|rec).all()
        if name=='broad':
            for m,b in zip((active,weak,rec),h.classify(a,d)):np.testing.assert_array_equal(m,b)
            np.testing.assert_array_equal(match,k.match(a,index)[2])
        yield name,match,(active,weak,rec),int(keep.sum())

def weights(groups):
    unique,rev=np.unique(groups,return_inverse=True)
    n=len(unique)
    rng=np.random.default_rng(SEED)
    return n,rev,rng.multinomial(n,np.full(n,1./n),size=8192).astype('d')

def level(y,cnt,design):
    n,rev,w=design
    num=np.bincount(rev,weights=y)
    den=np.bincount(rev,weights=cnt)
    draws=w@den
    full=den.sum()
    if not full:return (0,0)+(np.nan,)*5
    ok=draws>0
    rep=(w[ok]@num)/draws[ok]
    eligible=den<full
    loo=(num.sum()-num[eligible])/(full-den[eligible])
    lo,hi=np.quantile(rep,[.025,.975])if (den>0).sum()>1 else (np.nan,np.nan)
    return int((den>0).sum()),int(ok.sum()),num.sum()/full,lo,hi,loo.min()if len(loo)else np.nan,loo.max()if len(loo)else np.nan

def score(a):
    digests={**k.PINS,**h.PINS,'types':TYPE,'events':PINS['events']}
    assert all(sha(getattr(a,name))==v for name,v in digests.items())
    d=h.opened(a,'assays',[])
    data=k.fields(a.surface,'t','published','y')
    study=k.prefix(a.surface,'study')
    group=k.prefix(a.surface,'group')
    y=data['y'];common=data['published']
    seen=np.isfinite(y)&common[None,:]
    pos=(y>65)&seen
    methods=k.fields(a.controls,'ppb3_mean','ppb4_max','learned_dynamic')
    methods.update(k.fields(a.prior,'first'))
    methods.update(k.fields(a.current,'pool_full0.15','merged_full','rewired_full'))
    all_hits={m:evaluate(y,z,common)[:,6] for m,z in methods.items()}
    comps=h.h.source_controls(d)
    fixed={m:h.h.totals(d,comps[m],True)for m in ['ordinary','PPB3','PPB4']}
    frames={n:[]for n in ['fixed','paired','coverage','polarity','selectivity','preference']}
    cohorts={s:study==s for s in STUDIES}
    cohorts.update(all=np.ones(947,bool),exclude_gao=study!='gao',
                   conservative=~np.isin(study,['gao','hotspot','pkis1']))
    designs={s:weights(group[ix])for s,ix in cohorts.items()}
    for name,pair,signs,reports in exposures(a,d,data['t']):
        print(name,reports,flush=True)
        if name=='broad':original=pair
        if name=='omit_gao':
            # Study-level polarity check, holding all original measured pairs.
            residual=original&~pair&seen
            for s,ix in cohorts.items():
                for m,z in methods.items():
                    values=evaluate(np.where(seen,np.where(residual,100.,0.),np.nan),z,common)[:,6]
                    frames['polarity'].append(dict(cohort=s,method=m,
                     unique_to_gao=int(residual[ix].sum()),above65=int((residual&pos)[ix].sum()),
                     top10=values[ix].sum(),total_slots=np.minimum(10,seen[ix].sum(1)).sum()))
        raw={m:evaluate(np.where(seen,np.where(pair,0.,y),np.nan),z,common)[:,6]for m,z in methods.items()}
        count=(pos&~pair).sum(1)
        for s,ix in cohorts.items():
            desc=dict(definition=name,cohort=s)
            frames['coverage'].append(dict(**desc,records=reports,compounds=int(ix.sum()),groups=designs[s][0],
                 active=pos[ix].sum(),unlisted=count[ix].sum(),queries=int((count[ix]>0).sum()),
                 excluded=(pair&seen)[ix].sum(),excluded_active=(pair&pos)[ix].sum()))
            for m,hits in raw.items():
                frames['fixed'].append(dict(**desc,method=m,hits=hits[ix].sum(),
                   unlisted=count[ix].sum(),fraction=hits[ix].sum()/max(1,count[ix].sum()),
                   listed_hits=all_hits[m][ix].sum()-hits[ix].sum(),all_hits=all_hits[m][ix].sum()))
                if m not in ('pool_full0.15','first','learned_dynamic','merged_full'):continue
                for ctrl in ('ppb3_mean','ppb4_max','rewired_full'):
                    more=hits[ix]-raw[ctrl][ix]
                    n,valid,point,lo,hi,mn,mx=level(more,count[ix],designs[s])
                    frames['paired'].append(dict(**desc,method=m,reference=ctrl,net=more.sum(),
                        groups=n,draws=valid,effect=point,lo=lo,hi=hi,omit_min=mn,omit_max=mx))
        parts=h.masks(d,*signs)
        pieces={k:parts[k]for k in ['neither','only_active','only_weak','both_listed','no_receptor']}
        for j,metric in enumerate(['choice','order','both']):
            result=h.stats(d,metric,{m:v[j].astype('d')for m,v in fixed.items()},pieces,['PPB3','PPB4'])
            for key,tbl in zip(['selectivity','preference'],result[:2]):
                frames[key].extend(dict(definition=name,**r)for r in tbl)
    a.out.mkdir(exist_ok=True,parents=True)
    files={}
    for key,data in frames.items():
        dst=a.out/(key+'.tsv')
        table(dst,data);files[key]=sha(dst)
    write(a.out/'verified.json',dict(sources=digests,seed=SEED,draws=8192,
        code=sha(__file__),rdkit=rdBase.rdkitVersion,tables=files,
        scoring=[sha(m.__file__)for m in [h,h.h,k,k.b]]))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in [*dict.fromkeys([*k.PINS,*h.PINS]),'events','types','out']:
        p.add_argument('--'+key,type=Path,required=True)
    score(p.parse_args())
