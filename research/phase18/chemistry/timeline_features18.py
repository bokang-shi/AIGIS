"""Snapshot features and a time-forward protocol for first supporting assays.

No late molecules, off-axis observations or evaluation target memberships
are opened. Target-axis numbers only join metadata and historical studies.
"""
import sys,gzip,re,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from paths18 import *
import timeline18 as tl
from scipy import sparse
from collections import Counter
N=20429
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
DATING='f0ad0af282782d498f7550987a02775a29c15eeefdcf6179d69f2aa4ba21258f'
BANK='43667eb8a85fc7c76ece0dce43a748915241ab7c967900a5b3a96f9334f06516'
ASSAY='02a2e89223c67ba927c736d4a6ae8b35a308f22e463ed6d98656ffef2ab1ffd1'
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
DIR=tl.DIR;VERSIONS=tuple(sorted(tl.RELEASES))
SPLITS=('go_F','go_P','go_C','family','structural','path','keywords','category')
LINKS=('PDB','BRENDA','DrugBank','ChEMBL','Reactome','STRING','GO','BindingDB','BioGRID','IntAct','InterPro','PROSITE','Pfam','PharmGKB','Gene3D','GeneID','MIM','DisGeNET')
def history():
 assert SCOPE=='publication'and LOCAL
 axis=common_axis(A/'full');assert str(axis['axis_sha256'])==AXIS
 bank=A/'date/deploy/common_training.npz';assert sha(bank)==BANK
 r=read(bank,'tr','guard');assert str(r['guard'])==GUARD
 i=r['tr'];assert len(i)==328497 and np.all(np.diff(i)>0)
 g=I/'evaluation/publication_guard18.npz';d=I/'evaluation/dated17.npz'
 assert sha(g)==GUARD and sha(d)==DATING
 assert read(g,'conservative_keep17')['conservative_keep17'][i].all()
 year=read(d,'study_year','study_sha256','study_recovered')
 assert str(year['study_sha256'])==ASSAY and sha(B/'study.npz')==ASSAY
 s=read(B/'study.npz','t','doc','i','y')
 t=axis['legacy_to_row'][s['t'][i]];yr=year['study_year'][i]
 assert len(np.unique(t))==1593 and t.min()>=0 and yr.max()==2023
 e=dict(t=t,year=yr,lig=s['i'][i],doc=s['doc'][i],active=s['y'][i],imputed=year['study_recovered'][i])
 # One document is assigned a unique available year. When its records
 # disagree, delay that entire document to the last assigned year.
 docs,inv=np.unique(e['doc'],return_inverse=True);inv=inv.ravel()
 years=np.zeros(len(docs),'i4');np.maximum.at(years,inv,yr)
 e['year']=years[inv]
 return axis,e
def risk_set(e,year):
 t,yr=e['t'],e['year'];prior=yr<=year
 def counts(ix):
  return np.bincount(t[ix],minlength=N).astype('f')
 def unique(ix,k):
  z=np.unique(e[k][ix].astype('i8')*N+t[ix])
  return np.bincount(z%N,minlength=N).astype('f')
 age=np.full(N,3000,'i4');np.minimum.at(age,t[prior],yr[prior])
 seen=age<=year
 recent=prior&(yr>=year-2)
 feat=dict(observed=seen.astype('f'),recent=(counts(recent)>0).astype('f'),
   docs=np.log1p(unique(prior,'doc')),molecules=np.log1p(unique(prior,'lig')),
   first=np.where(seen,np.exp(-np.maximum(0,year-age)*.24),0.).astype('f'),
   growth=np.log1p(counts(recent))-np.log1p(counts(prior))*.50)
 def incident(mask):
  return (counts((yr>year)&(yr<=year+2)&mask)>0)&~seen
 event=incident(np.ones_like(yr,bool));response=incident(e['active']==1);observed=incident(~e['imputed'])
 assert not (response&~event).any()
 return ~seen,event,response,observed,feat
def terms(s):
 for line in s.splitlines():
  if line.startswith('DR   '):
   vals=[x.strip()for x in line[5:].split(';')]
   if len(vals)<2:continue
   db,key=vals[:2]
   if db=='GO'and len(vals)>=3 and vals[2][0]in 'FPC':yield 'go_'+vals[2][0],key
   elif db in ('Pfam','InterPro'):yield 'family',key
   elif db in ('Gene3D','PANTHER'):yield 'structural',key
   elif db in ('Reactome','BRENDA'):yield 'path',db+':'+key
  elif line.startswith('KW   '):
   for tag in line[5:].rstrip('.').split(';'):
    tag=tag.strip().lower()
    if tag and tag not in ('reference proteome','complete proteome'):yield 'keywords',tag
  elif line.startswith('DE   '):
   for code in re.findall(r'EC=([0-9.-]+)',line):
    yield 'category','ec.'+'.'.join(code.split('.')[:2])
def record(row,year):
 s=row['annotations']
 out={};years=[int(x.split(',')[0][-4:])for x in row['dates']]
 assert 3==len(years)and max(years)<=year
 out['count_entry_age']=year-years[0];out['count_sequence_age']=year-years[1];out['count_update_age']=year-years[2]
 for j,k in enumerate(('sequence','entry')):
  it=re.search(r'version (\d+)',row['dates'][j+1],re.I)
  out['count_'+k+'_ver']=np.log1p(float(it.group(1))if it else 0.)
 out['count_reference']=np.log1p(row['references'])
 out['count_literature']=np.log1p(row['pubmed'])
 y=[k for k in row['pubyears']if 1900<=k<=year]
 out['count_last_paper']=year-max(y)if y else 130
 out['count_span']=max(y)-min(y)if y else 0
 out['count_recent']=np.log1p(sum(k>=year-3 for k in y))
 out['count_length']=np.log(max(1,row['length']))
 out['count_annotation']=np.log1p(len(s))
 out['count_keywords']=np.log1p(s.count('KW   '))
 out['structure_availability']=np.log1p(len(row['pdb']))
 chemical=('ChEMBL','DrugBank','BindingDB','PharmGKB')
 for name in LINKS:
  group='link_'if name in chemical else 'structure_'if name=='PDB'else 'annotation_'
  out[group+name]=np.log1p(row['links'].get(name,0))
 for key in ('BINDING','ACT_SITE','DOMAIN','MOTIF','SITE','REGION'):
  out['site_'+key]=np.log1p(s.count('FT   '+key+' '))
 for key in ('CATALYTIC ACTIVITY','COFACTOR','PATHWAY','SUBCELLULAR LOCATION','SIMILARITY'):
  out['site_'+key.replace(' ','_')]=np.log1p(s.count('-!- '+key))
 out['site_enzyme']=int('EC='in s)
 out['site_chemistry']=np.log1p(s.count('ChEBI:'))
 out['site_evidence']=np.log1p(s.count('ECO:'))
 return out
def annotation(version,axis):
 d=DIR/version;f=d/'registry.json';meta=load(f);y=int(version[:4])
 p=d/meta['file'];assert sha(p)==meta['sha256']and meta['release']==version and (meta['bytes'],meta['md5'])==tl.RELEASES[version]
 known={str(k):i for i,k in enumerate(axis['acc'])};seen=set()
 covered=np.zeros(N,bool);mismatch=covered.copy()
 items={};bag=[];ref={}
 with gzip.open(p,'rt',encoding='utf8')as stream:
  for line in stream:
   row=json.loads(line);key=row['acc'][0]
   assert key not in seen;seen.add(key)
   j=known.get(key)
   if j is None:continue
   if row['sequence_sha256']!=axis['seq_sha256'][j]:
    mismatch[j]=True;continue
   covered[j]=True;items[j]=record(row,y)
   for name,tag in sorted(set(terms(row['annotations']))):
    code=ref.setdefault((name,tag),len(ref));bag.append((j,code))
 assert len(seen)==meta['reviewed_human'] and covered.sum()>12000
 if y==2023:assert covered.sum()==20141
 keys=sorted(next(iter(items.values())))
 out={k:np.zeros(N,'f')for k in keys}
 for j,feat in items.items():
  assert len(feat)==len(keys)
  for k in keys:out[k][j]=feat[k]
 out['count_present']=covered.astype('f')
 # No feature distinguishes a changed sequence from an absent snapshot.
 a,b=np.asarray(bag,'i4').T
 X=sparse.csr_matrix((np.ones(len(a),'f'),(a,b)),shape=(N,len(ref)))
 assert X.max()==1.
 return out,X,np.array([SPLITS.index(key[0])for key in ref],'i2'),covered,mismatch,sha(f)
def exposure(X,labels,state):
 # Graph conditional on the current snapshot only. For risk-set targets
 # the row under assessment has no assay activity in any descriptor.
 result={};sizes={}
 vec=np.column_stack(tuple(state.values())).astype('f')
 for gid,key in enumerate(SPLITS):
  x=X[:,labels==gid].tocsr();x.sort_indices()
  assert x.shape[1]>0,(key,x.shape)
  denom=np.asarray(x.sum(0)).ravel()
  size=np.asarray(x.sum(1)).ravel()
  assert (denom>0).all()
  sizes[key]=[int(x.nnz),int(x.shape[1]),int((size>0).sum())]
  pre='rel_'+key+'_'
  result[pre+'n']=np.log1p(size)
  result[pre+'broad']=np.asarray(x@np.log1p(denom)).ravel()/size.clip(1.)
  counts=x.T@vec
  w=1./np.sqrt(denom+5.)
  total=(x@w).clip(.001)
  for k,v in enumerate(state):
   z=counts[:,k]
   signal=z/(denom+5.)
   result[pre+v+'_mean']=(x@(signal*w))/total
   result[pre+v+'_peak']=x.multiply(signal[None,:]).tocsr().max(1).toarray().ravel()
   if k==0:
    result[pre+'any']=(x@(z>0).astype('f'))/size.clip(1.)
    result[pre+'support']=np.log1p(x@z)
    result[pre+'uniq']=(x@(denom<=2).astype('f'))/size.clip(1.)
 return result,sizes
def build(version,axis,e):
 tag='time_feature_'+version
 if (J/(tag+'.json')).exists():verified(tag);return
 start=time.time()
 year=int(version[:4]);risk,label,response,original,state=risk_set(e,year)
 x,sparse_graph,kinds,covered,mismatch,source=annotation(version,axis)
 extra,sizes=exposure(sparse_graph,kinds,state);x.update(extra)
 cols=np.array(sorted(x));matrix=np.stack([x[k]for k in cols],1).astype('f')
 assert np.isfinite(matrix).all()and matrix.shape[0]==N
 assert not matrix[~covered].any()
 def report(k):return dict(total=int(k.sum()),profile=int(covered[k].sum()),missing=int((~covered[k]).sum()))
 profile=dict(present=int(covered.sum()),sequence_mismatch=int(mismatch.sum()),risk=report(risk),event=report(label),active=report(response),event_unimputed=report(original))
 if year==2023:assert not label.any()and not response.any()and risk.sum()==18836
 f=O/'timeline'/(version+'.npz')
 save(f,x=matrix,features=cols,version=version,risk=risk,event=label,active=response,non_imputed=original,
  covered=covered,axis=AXIS,source=source,assignable=year<2023)
 done(tag,[f],source=sha(Path(__file__)),metadata=source,study=ASSAY,bank=BANK,guard=GUARD,dated=DATING,axis=AXIS,
       metrics=profile,terms=sizes,width=len(cols),seconds=time.time()-start)
 stamp(version,profile,round(time.time()-start,2))
if __name__=='__main__':
 axis,e=history()
 for v in sys.argv[1:]or VERSIONS:build(v,axis,e)
