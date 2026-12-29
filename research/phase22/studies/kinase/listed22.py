"""Sensitivity of six issued kinase panels to reconstructed association overlap.

All inputs contain fixed development scores or metadata. Do not use the
overlap labels for model training, gating or ranking. The join is a proxy
and reveals no comparator's actual training membership.
"""
import argparse,os,sys,zipfile
from pathlib import Path
import numpy as np
from rdkit import Chem,rdBase
import screen19 as b

PINS={
 'surface':'eeb06811d5d38e03587c0b859ec6ba181ab2a8fbf0fb62e1d0744e527dc9a958',
 'ligands':'1a2c0be8702012f2aaf8f20b4e8b051a8bb1fb1a29025896c8eef526dba8fc18',
 'proteins':'dce5b61530b73d5071169e81774378772c1644582e75cb541a3760a8f444f772',
 'reports':'747daf37c580315c6788dc733d359b70d2bc8c3cbc05446cce363e650f49f019',
 'controls':'1562cd4e555e9cf4b10ff3afa5d6bd41ba7ab0f90b134f36f1bc70ec2d6d3374',
 'prior':'568888476ab87c1e0679641cb6a1bb3e6f2b18707fd8634ba57eaf4759f0a8e3',
 'current':'1af37999ed5a5ac1c08724791550347ca92ab6c1c926242589c60565c72af70e'}
N,P=947,424

def prefix(p,field,start=0):
    # Never decode records beyond the designated development slice.
    with zipfile.ZipFile(p)as z,z.open(field+'.npy')as f:
        assert np.lib.format.read_magic(f)==(1,0)
        sh,order,dt=np.lib.format.read_array_header_1_0(f)
        assert not order and not dt.hasobject and sh==(start+2045,)
        f.seek(dt.itemsize*start,os.SEEK_CUR)
        return np.frombuffer(f.read(dt.itemsize*N),dt).reshape(N).copy()

def fields(path,*keys):
    with np.load(path,allow_pickle=False)as z:
        return {k:z[k]for k in keys}

def match(paths,index):
    smiles=prefix(paths.ligands,'text',63869)
    keys=[]
    for s in smiles:
        mol=Chem.MolFromSmiles(str(s))
        assert mol is not None
        parent=max(Chem.GetMolFrags(mol,asMols=True),key=lambda m:m.GetNumHeavyAtoms())
        keys.append([Chem.MolToInchiKey(m)[:14]for m in (mol,parent)])
    keys=np.array(keys,'S14')
    assert np.all(keys!=b'')
    protein=fields(paths.proteins,'chembl_target_id')['chembl_target_id']
    assert len(protein)==len(np.unique(protein))==2637
    assert index.shape==(P,) and len(np.unique(index))==P and index.min()>=0
    r=fields(paths.reports,'key','ids','q','t')
    assert len(r['q'])==2467948 and len(r['ids'])==7546
    mapping={code:i for i,code in enumerate(protein)}
    target=np.array([mapping.get(t,-1)for t in r['ids']],'i8')[r['t']]
    lookup=np.unique(keys)
    loc=np.searchsorted(lookup,r['key'])
    loc[lookup[loc.clip(max=lookup.size-1)]!=r['key']]=-1
    source=loc[r['q']]
    keep=(source>=0)&(target>=0)
    hits=np.unique(source[keep]*2637+target[keep])
    addresses=np.searchsorted(lookup,keys)
    any_human=np.isin(addresses,source[keep]).any(1)
    any_broad=np.isin(addresses,loc[loc>=0]).any(1)
    same=np.isin(addresses[:,:,None]*2637+index[None,None,:],hits)
    pair=same.any(1)
    assert (any_human|~pair.any(1)).all() and (any_broad|~any_human).all()
    return any_broad,any_human,pair,same[:,0]

def effects(x,g,idx,seed=82235):
    groups,inv=np.unique(g[idx],return_inverse=True)
    n=len(groups)
    if n<2:return n,np.nan,np.nan,np.nan,np.nan,0,0
    values=np.bincount(inv,weights=x[idx])
    w=np.bincount(inv)
    r=np.random.default_rng(seed)
    take=r.integers(0,n,size=(4096,n))
    q=values[take].sum(1)/w[take].sum(1)
    omitted=(values.sum()-values)/(w.sum()-w)
    return n,*np.quantile(q,[.025,.975]),omitted.min(),omitted.max(),int((values>0).sum()),int((values<0).sum())

def examine(paths):
    assert all(b.sha(getattr(paths,k))==v for k,v in PINS.items())
    methods=fields(paths.controls,'ppb3_mean','ppb4_max','learned_dynamic')
    methods.update(fields(paths.prior,'first'))
    methods.update(fields(paths.current,'pool_full0.15','merged_full','rewired_full'))
    assert all(a.shape==(N,P) and np.isfinite(a).all()for a in methods.values())
    rows=[];contrasts=[];exposure=[];known=[]
    data=fields(paths.surface,'t','y','published')
    y=data['y'];common=data['published']
    assert y.shape==(N,P) and common.dtype==bool and common.sum()==364
    study=prefix(paths.surface,'study');groups=prefix(paths.surface,'group')
    assert set(study)==set(b.STUDIES)
    broad,human,pair,exact=match(paths,data['t'])
    seen=np.isfinite(y)&common[None,:]
    pos=(y>65)&seen
    listed=(pos&pair).any(1)
    for name in b.STUDIES:
        use=study==name
        def count(z):return int(z[use].sum())
        exposure.append(dict(study=name,n=count(np.ones(N)),broad=count(broad),human=count(human),
            measured=count(seen),positive=count(pos),listed_measured=count(seen&pair),
            listed_positive=count(pos&pair),exact_positive=count(pos&exact),
            positive_compounds=count(pos.any(1)),with_listed_positive=count(listed),
            with_unlisted_positive=count((pos&~pair).any(1)),both=count(listed&(pos&~pair).any(1))))
    orders={}
    for panel,keep in [('original',seen),('unlisted_pairs',seen&~pair),
                       ('direct_key_unlisted',seen&~exact),('listed_pairs',seen&pair)]:
        test=np.where(keep,y,np.nan)
        orders[panel]={k:b.evaluate(test,z,common)for k,z in methods.items()}
    for setting,key,which in [
       ('original','original',np.ones(N,bool)),('unlisted_pairs','unlisted_pairs',np.ones(N,bool)),
       ('direct_key_unlisted','direct_key_unlisted',np.ones(N,bool)),('listed_pairs','listed_pairs',np.ones(N,bool)),
       ('unlisted_compound','original',~broad),('unlisted_human','original',~human),
       ('no_listed_positive','original',~listed),('listed_positive','original',listed),
       ('both_before','original',listed&(pos&~pair).any(1)),
       ('both_after','unlisted_pairs',listed&(pos&~pair).any(1))]:
        scores=orders[key]
        for name in b.STUDIES:
            ix=which&(study==name)
            valid=ix&(scores['first'][:,1]>0)
            if not ix.any():continue
            for k,v in scores.items():
                record=b.summary(v[ix])
                rows.append(dict(study=name,cohort=setting,method=k,**record))
                if k.startswith('ppb')or not valid.any():continue
                for ref in ['ppb3_mean','ppb4_max']:
                    for metric in ['map10','recall','hit1','average_precision','auroc']:
                        j=b.METRICS.index(metric)
                        mask=valid if metric!='auroc' else valid&(v[:,1]<v[:,0])
                        if not mask.any():continue
                        delta=v[:,j]-scores[ref][:,j]
                        n,lo,hi,mn,mx,up,down=effects(delta,groups,mask)
                        contrasts.append(dict(study=name,cohort=setting,method=k,reference=ref,metric=metric,
                          n=int(mask.sum()),groups=n,difference=float(delta[mask].mean()),lo=lo,hi=hi,
                          min_leave_one_group=mn,max_leave_one_group=mx,up=up,down=down))
    # Partition retrieved positives with original ranks held fixed. Synthetic
    # negatives serve only to keep each excluded positive in its old position.
    for name in b.STUDIES:
        ix=study==name
        for k,z in methods.items():
            total=orders['original'][k][ix,6].sum()
            x=b.evaluate(np.where(seen,np.where(pair,y,0),np.nan),z,common)
            x0=b.evaluate(np.where(seen,np.where(pair,0,y),np.nan),z,common)
            np.testing.assert_allclose(x[:,6]+x0[:,6],orders['original'][k][:,6],rtol=0,atol=1e-9)
            known.append(dict(study=name,method=k,active=int(pos[ix].sum()),hits=total,
                         listed=int((pos&pair)[ix].sum()),hits_listed=x[ix,6].sum(),
                         unlisted=int((pos&~pair)[ix].sum()),hits_unlisted=x0[ix,6].sum()))
    for k,expected in [('ppb3_mean',.5998045964705235),('ppb4_max',.41356002523759416),('first',.3861924699411156)]:
        row=next(r for r in rows if r['cohort']=='original' and r['study']=='pkis1' and r['method']==k)
        assert row['n']==184 and row['with_hits']==123 and abs(row['map10']-expected)<1e-12
    paths.out.mkdir(exist_ok=True,parents=True)
    seals={}
    for k,t in [('exposure',exposure),('scores',rows),('contrasts',contrasts),('fixed',known)]:
        dst=paths.out/(k+'.tsv')
        b.table(dst,t);seals[k]=b.sha(dst)
    b.write(paths.out/'verified.json',dict(code=b.sha(Path(__file__)),inputs=PINS,development=N,
            rdkit=rdBase.rdkitVersion,scorer=b.sha(Path(b.__file__)),tables=seals,draws=4096,seed=82235))
    print(next(r for r in exposure if r['study']=='pkis1'))
    for r in rows:
        if r['study']=='pkis1'and r['cohort']in ('original','unlisted_pairs','unlisted_compound')and r['method']in ('ppb3_mean','ppb4_max','pool_full0.15'):
            print(r['cohort'],r['method'],r['with_hits'],round(r['map10'],6))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in [*PINS,'out']:p.add_argument('--'+k,type=Path,required=True)
    examine(p.parse_args())
