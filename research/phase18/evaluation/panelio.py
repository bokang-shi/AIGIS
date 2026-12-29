"""Phase XVIII private, retrospective development panels. Never import any final evaluation."""
from pathlib import Path
import os, io, sys, hashlib, json, csv, time
import numpy as np
import pandas as pd

R=Path(os.environ.get('AIGIS_ROOT',Path.home()/'Documents/Ballester-runtime/aigis')).resolve()
BASE=R/'phase18_2026-12-25';OUT=BASE/'evaluation';OUT.mkdir(exist_ok=True,parents=True)
REG=BASE/'registry';H=Path(__file__).resolve().parent
ARC=H.parents[1];P11=ARC/'phase11_2026-12-12/coverage_inventory'
E=R/'phase12_expansion_2026-12-16';P13=R/'phase13_2026-12-18';C13=P13/'competition/outputs'
P16=R/'phase16_2026-12-20';M16=P16/'response/matched'
O=R/'phase17_2026-12-20/protein'
C=246571;CP=481044
def stamp(*a):print(time.strftime('%FT%TZ',time.gmtime()),*a,flush=True)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb')as fp:
  for s in iter(lambda:fp.read(1<<20),b''):h.update(s)
 return h.hexdigest()
def load(path,*keys):
 with np.load(path,allow_pickle=False)as z:return {k:z[k]for k in (keys or z.files)}
def save(path,**a):
 path=Path(path);tmp=path.with_suffix('.part'+str(os.getpid()))
 for k,v in a.items():
  assert np.asarray(v).dtype.kind!='O',k
 with tmp.open('wb')as f:np.savez(f,**a)
 os.replace(tmp,path)
def write(path,x):
 tmp=path.with_suffix('.part'+str(os.getpid()));tmp.write_text(x,encoding='utf8');os.replace(tmp,path)
def logjson(path,x):
 write(path,json.dumps(x,sort_keys=True,indent=1,allow_nan=False,default=lambda v:v.item())+'\n')
def tsv(path,rows):
 rows=list(rows)
 f=io.StringIO()
 w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
 w.writeheader();w.writerows(rows);write(path,f.getvalue())
def strarr(a):return np.asarray(a,dtype=str)
def axis():return load(REG/'axis.npz')
def hash_str(v):return hashlib.sha256(v if isinstance(v,bytes)else v.encode()).hexdigest() if v else ''
def table(p,**kw):return pd.read_table(p,keep_default_na=False,**kw)
def get17():
 # Label-free donor mask construction. Deliberately omit response values.
 d=load(O/'study.npz','ids','i','lig','t','e','doc')
 assert d['ids'].shape==(240092,) and len(d['t'])==328829 and len(np.unique(d['i']))==238763
 assert np.array_equal(d['lig'],d['ids'][d['i']]);assert d['lig'].max()<CP
 s=load(P16/'core/displacement/cold_scope.npz','omit','targets')
 assert len(s['omit'])==12798 and len(s['targets'])==396
 assert not np.intersect1d(s['omit'],d['doc']).size and not np.intersect1d(s['targets'],d['t']).size
 return d
def bydoc(tag):
 # Reconstruct the sorted reference document namespace using approved C/P metadata.
 p=OUT/f'docs_{tag}.npz'
 if p.is_file():return load(p)
 a=load(P13/f'analogues/indices/{tag}.npz','observations','parents')
 # Source registry contains training rows only.
 b=pd.DataFrame(a['observations'][:,:3].astype('i4'),columns=['lig','e','t'])
 b['id']=a['parents'][b.lig];assert not b.duplicated(['id','t','e']).any()
 if tag=='P23':
  q=table(E/'bdb_pairs.tsv.gz',usecols=['mid','t','lane','doc','year','origin'])
  q=q[q.origin.eq('patent') & q.year.le(2023)&q.mid.isin(a['parents'])].copy()
  q['e']=q.lane.eq('I').astype('i4')
  u=b.merge(q.rename(columns=dict(mid='id')),on=['id','t','e'],validate='1:m')
 elif tag=='C':
  P7=R/'phase7/2026-12-10/iteration2/tables'
  pos=np.load(R/'phase4b/2026-12-06/manifests/compound_disjoint_keep_positions.npy')
  lig=table(P7/'pharmacological_ligands.tsv.gz',usecols=['position','ligand_id','compound_disjoint'])
  ix=pd.DataFrame(dict(position=pos[a['parents']],id=a['parents'])).merge(lig,on='position',validate='1:1')
  assert ix.compound_disjoint.all() and len(ix)==len(a['parents'])
  b['ref_sign']=a['observations'][:,3]
  tabs=[]
  for v in pd.read_table(P7/'quantitative_observations.tsv.gz',usecols=['ligand_id','target','standard_type','doc_id','standard_relation','standard_value','year'],chunksize=60000,low_memory=False):
   v=v[v.standard_type.isin(['Ki','Kd','IC50'])]
   v=v.merge(ix[['id','ligand_id']],on='ligand_id',validate='m:1')
   v['e']=v.standard_type.eq('IC50').astype('i4')
   exact=v.standard_relation.eq('=')
   weak=(v.standard_relation.eq('>')&v.standard_value.ge(1000)) | (v.standard_relation.eq('>=')&v.standard_value.gt(1000))
   v['eq']=exact
   tabs.append(v.loc[exact|weak,['id','target','e','doc_id','year','eq']])
  q=pd.concat(tabs,ignore_index=True).rename(columns=dict(target='t',doc_id='doc'))
  u=b.merge(q,on=['id','t','e'],validate='1:m')
  u=u[u['eq']|u.ref_sign.eq(0)].copy()
  u=u.groupby(['lig','e','t','doc'],as_index=False).year.max()
 else:raise ValueError(tag)
 ids,names=pd.factorize(u.doc,sort=True)
 assert ids.min()==0 and len(names)==ids.max()+1
 u['doc']=ids
 base=pd.DataFrame(load(C13/f'study_context/{tag}.npz','lig','t','e','doc','year'))
 check=base.merge(u[['lig','t','e','doc','year']],on=['lig','t','e','doc'],validate='1:1')
 assert len(check)==len(base)==len(u)
 assert np.allclose(check.year_x,check.year_y,equal_nan=True)
 out=dict(doc=strarr(names),year=u.groupby('doc').year.max().to_numpy('f4'))
 assert np.nanmax(out['year'])<=2023
 save(p,**out);stamp(tag,len(names),'study IDs verified',len(u),'events')
 return out
def donor_identity():
 p=OUT/'donor_keys.npz'
 if p.is_file():return load(p)
 x,y=[load(M16/f'identity_{tag}.npz')for tag in ('C','P23')]
 raw=load(E/'mammal34/permitted_keys.npz','key')['key'][x['parent']]
 assert np.array_equal(raw[:,0],x['connect'])
 raw=np.r_[raw[:,1],y['connect']];neut=np.r_[x['connect'],y['connect']]
 neut=np.where(neut==b'',raw,neut)
 sc=np.r_[x['scaffold'],y['scaffold']]
 z=load(M16/'blocks.npz','keys','sc','fp')
 assert np.array_equal(z['keys'],np.unique(np.r_[raw,neut],return_inverse=True)[1].reshape(2,-1))
 code=np.unique(sc,return_inverse=True)[1].ravel();code[sc==b'']=-1
 assert np.array_equal(code,z['sc'])
 u=np.load(P16/'response/allcp.npy',mmap_mode='r')
 hfp=np.array([hashlib.sha256(v).hexdigest() for v in u[:,0]],dtype='S64')
 assert len(np.unique(hfp))==len(np.unique(z['fp']))
 d=get17();f=np.load(O/'prints.npy',mmap_mode='r')
 used=np.unique(d['i'])
 for j in range(0,len(used),32768):
  ii=used[j:j+32768]
  assert np.array_equal(f[ii],u[d['ids'][ii]].view('u1'))
 v=dict(conn=raw,neutral=neut,scaffold=sc,hfp=hfp)
 save(p,**v);stamp('Donor chemistry verified on',len(used),'ligand indices')
 return v
if __name__=='__main__':
 for tag in sys.argv[1:]:
  if tag=='chemistry': donor_identity()
  else:bydoc(tag)
