"""Training exposures and overlap sensitivities for the corrected multi-bank analysis.

This audit checks membership and metadata. It does not adjust the fitted scores or
use any excluded outcomes. A cross-fitted allocation on fixed receivers is a different
claim from full-data isolation across every stage of two independently fitted banks.
"""
from staged_inputs18 import *
from scipy.sparse import load_npz,bmat
from scipy.sparse.csgraph import connected_components
@lru_cache(None)
def chemistry():
 return load(OUT/'donor_keys.npz','conn','neutral','scaffold','hfp')
@lru_cache(None)
def study_ids(name):
 if name not in HELD:raise ValueError(name)
 g,_,meta,_=assets()
 a=load(OUT/f'{name}_held.npz','ix','doc_id','report_pair','report_doc')
 keep=g['conservative_'+name+'_query_keep']
 pair=g['conservative_'+name+'_pair_keep']
 i=a['ix'][keep];doc=a['doc_id'][a['report_doc'][pair[a['report_pair']]]]
 assert g['conservative_'+name+'_report_keep'][pair[a['report_pair']]].all()
 return i,np.unique(doc)
def lookup(keys):
 return pd.Index(pd.unique(keys[keys!=b'']))
def source(ids,doc):
 key=chemistry()
 conn=np.r_[key['conn'][ids],key['neutral'][ids]]
 return dict(conn=lookup(conn),scaffold=lookup(key['scaffold'][ids]),hfp=lookup(key['hfp'][ids]),doc=np.unique(doc))
@lru_cache(None)
def held_bank(name):
 if name not in HELD:raise ValueError(name)
 guard,axis,s,_=assets()
 file=REG/f'date/deploy/{name}_training.npz'
 reg=load(file,'tr','guard');tr=reg['tr']
 assert str(reg['guard'])==GATE_SHA and guard['conservative_keep17'][tr].all()
 target=axis['legacy_to_row'][s['t'][tr]];assert target.min()>=0
 data=source(np.unique(s['lig'][tr]),s['doc'][tr])
 data.update(pair=target+AXIS*s['i'][tr].astype('i8'),sequence=np.unique(axis['seq_group'][target]))
 return data
@lru_cache(None)
def calibration():
 _,_,meta,_=assets()
 ids,docs=zip(*(study_ids(name)for name in HELD))
 return source(np.unique(meta['ids'][np.concatenate(ids)]),np.concatenate(docs))
def pollutants(key,bank):
 def check(name,b):
  val=key[name]
  if val.dtype.kind=='U':val=val.astype('S')
  return (val!=b'')&(bank[b].get_indexer(val)>=0)
 return dict(raw=check('conn','conn'),neutral=check('neutral','conn'),morgan=check('hfp','hfp'),scaffold=check('scaffold','scaffold'))
def held_opposite(s):
 _,axis,meta,_=assets()
 ix,doc=study_ids(s.name)
 ids=meta['ids'][ix]
 query={k:v[ids]for k,v in chemistry().items()}
 keys=s.t+AXIS*ix[s.q].astype('i8')
 results=[];scopes={}
 held=~s.direct[s.t]
 assert np.isin(s.study,doc).all()
 for nm in HELD:
  bank=held_bank(nm)
  flags=pollutants(query,bank)
  exposure=np.isin(s.study,bank['doc'])
  linked=np.bincount(s.q[s.report_pair[exposure]],minlength=s.n)>0
  flags.update(shared_study=linked)
  bad=np.logical_or.reduce(list(flags.values()))
  pair=np.isin(keys,bank['pair']);seq=np.isin(axis['seq_group'][s.t],bank['sequence'])
  if nm==s.name:
   assert not bad.any()and not pair.any()and not seq[held].any()
  else:
   scopes['cross_bank_clean']=~bad[s.q]
   scopes['cross_bank_held']=~bad[s.q]&held
   isolated=~np.isin(s.component,s.component[bad])
   scopes['cross_component_clean']=isolated[s.q]
   scopes['cross_component_unseen']=isolated[s.q]&held&~seq
   scopes['both_banks_unseen']=~bad[s.q]&held&~seq
   scopes['both_banks_measured']=~bad[s.q]&s.scopes['both_measured']
   scopes['both_banks_positive']=~bad[s.q]&s.scopes['both_positive']
  studies=len(np.intersect1d(doc,bank['doc']))
  results.append(dict(panel=s.name,against=nm,queries=s.n,**{k:int(v.sum())for k,v in flags.items()},
   studies=studies,any_query=int(bad.sum()),clean_queries=int((~bad).sum()),pairs=len(keys),shared_pairs=int(pair.sum()),
   held_pairs=int(held.sum()),shared_held=int((held&pair).sum()),held_matching_sequence=int((held&seq).sum())))
 return results,{k:v for k,v in scopes.items()if v.any()}
def external(s):
 bank=calibration()
 d=load(OUT/f'{s.name}.npz','conn','neutral','hfp','scaffold','omit_doc17')
 query={k:v[s.back]for k,v in d.items()if k!='omit_doc17'}
 flags=pollutants(query,bank)
 bad=np.logical_or.reduce(list(flags.values()))
 papers=len(np.intersect1d(bank['doc'],d['omit_doc17']))
 if s.name!='offaxis_bdb':assert not bad.any()and not papers
 return dict(panel=s.name,against='both_held_episodes',queries=s.n,**{k:int(v.sum())for k,v in flags.items()},
  studies=papers,any_chemistry=int(bad.sum()),trained_admission=(s.name!='offaxis_bdb'))
@lru_cache(None)
def family():
 p=load_npz(REG/'full/pfam.npz').tocsr()
 assert p.shape[0]==AXIS
 ids=load(REG/'full/pfam_meta.npz','axis_sha256','acc')
 assert str(ids['axis_sha256'])==FULL and np.array_equal(ids['acc'],assets()[1]['acc'])
 matrix=bmat([[None,p],[p.T,None]],format='csr')
 _,components=connected_components(matrix,directed=False)
 return p,components[:AXIS]
def family_scope(s):
 p,g=family()
 donors=s.direct
 annotated=np.diff(p.indptr)>0
 domain=p[donors].getnnz(axis=0)>0
 linked=p[:,domain].getnnz(axis=1)>0
 connected=np.isin(g,g[donors])
 assert (connected[linked]).all()and not linked[~annotated].any()
 original=s.scopes['all'if s.name in HELD else 'identity']
 pick=original&~donors[s.t]
 scope={'domain_linked':pick&linked[s.t],
  'domain_distinct':pick&~linked[s.t]&annotated[s.t],
  'domain_missing':pick&~annotated[s.t],
  'domain_component_distinct':pick&~connected[s.t]&annotated[s.t]}
 assert np.array_equal(pick,scope['domain_linked']|scope['domain_distinct']|scope['domain_missing'])
 return {k:v for k,v in scope.items()if v.any()}
def chronology(s):
 assert s.name=='offaxis'
 d=load(OUT/'novelty18.npz','q','t','panel_sha256','axis_sha256',
  'no_earlier_target','no_earlier_target_or_chemical','no_earlier_chemical_or_scaffold')
 assert str(d['axis_sha256'])==FULL and str(d['panel_sha256'])==s.details['panel_sha256']
 assert np.array_equal(d['q'],s.q)and np.array_equal(d['t'],s.t)
 no=d['no_earlier_target'];strict=d['no_earlier_target_or_chemical']
 np.testing.assert_array_equal(strict,no&d['no_earlier_chemical_or_scaffold'])
 return dict(absent_history=s.scopes['identity']&no,
             absent_and_novel=s.scopes['novel']&strict,
             absent_no_assembly=s.scopes['novel_no_assembly']&strict,
             absent_focus=s.scopes['novel_focus']&strict)
def panels(s):
 rows=held_opposite(s)[1]if s.name in HELD else {}
 if s.name in HELD+OFF:rows.update(family_scope(s))
 if s.name=='offaxis':rows.update(chronology(s))
 return rows
def inspect():
 exposures=[];overlap=[];tables=[]
 for name in PANELS:
  s=build(name)
  if name in HELD:
   x,_=held_opposite(s);exposures.extend(x)
  else:overlap.append(external(s))
  d=panels(s)
  for k,v in d.items():
   tables.append(dict(panel=name,scope=k,queries=len(np.unique(s.q[v])),positive_queries=len(np.unique(s.q[v&(s.y==1)])),
      A=int(s.y[v].sum()),W=int((s.y[v]==0).sum()),targets=len(np.unique(s.t[v])),positive_targets=len(np.unique(s.t[v&(s.y==1)]))))
  stamp(name,[(k,int(v.sum()))for k,v in d.items()])
 tsv(H/'admission_overlap.tsv',exposures)
 tsv(H/'admission_external.tsv',overlap)
 tsv(H/'admission_strata.tsv',tables)
if __name__=='__main__':inspect()
