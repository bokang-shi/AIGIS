"""Historical metadata and archived fingerprints only. This module never loads signs."""
from pathlib import Path
import hashlib,numpy as np,sys,os,gzip,json,shutil,io
from types import SimpleNamespace as Box
from collections import Counter,defaultdict
MODULE=Path(__file__).resolve().parent
W=MODULE.parent.parent
A=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'
OUTPUT=A/'registry/participant_history'
S=A.parent/'phase17_2026-12-20/protein'
C=A/'chemistry';P=A/'publication';T=A/'evaluation'
PREVIOUS='f8e3730e5e49693d194d17944c6a3e19881f055fdc21badf68409c82735384d2'
JOURNAL={'2019_11':'69343d03c02a32b0c59d7448885534fafe48b2cb803746a252840dde4c637a2d','2021_04':'6837f0cd65356d7e2b04c5cd0ef2f12527e69d632d07b3772f0b7676b8eababd'}
DAYS=tuple(JOURNAL)
REV='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
BANK='43667eb8a85fc7c76ece0dce43a748915241ab7c967900a5b3a96f9334f06516'
OBS={}
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pin(p,k):
 assert sha(p)==k,p
 if p.is_relative_to(A):rel=p.relative_to(A)
 elif p.is_relative_to(W):rel=Path('code')/p.relative_to(W)
 elif p.is_relative_to(S):rel=Path('prior')/p.relative_to(S)
 else:raise ValueError('Unrecognized path')
 OBS[rel.as_posix()]=k
 return p
def read(p,k):
 pin(p,k);return json.loads(p.read_text('utf8'))
def fields(p,k,cols):
 with np.load(pin(p,k),allow_pickle=False)as z:return {v:z[v]for v in cols.split()}
def store(name,data):
 path=OUTPUT/name
 if path.exists():assert path.read_bytes()==data,path
 else:
  used=sum(f.stat().st_size for f in OUTPUT.iterdir()if f.is_file())
  if used+len(data)>2*2**20 or shutil.disk_usage(OUTPUT).free-len(data)<4.10*2**30:raise RuntimeError((name,len(data),used))
  with path.open('xb')as g:g.write(data)
 return sha(path)
def save(name,content):
 raw=(json.dumps(content,sort_keys=True,indent=1,allow_nan=False,default=lambda x:x.item())+'\n').encode('utf8')
 return store(name+'.json',raw)
def persist(name,z):
 b=io.BytesIO();np.savez_compressed(b,**z)
 return store(name+'.npz',b.getvalue())
def sig(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
sealed=read(A/'registry/participant_context/DELIVERY.json',PREVIOUS)
for name in ('contexts','stability','conditional'):
 pin(MODULE.parent/'participant_context'/(name+'.py'),sealed['files']['code/registry/participant_context/'+name+'.py']['sha256'])
pin(W/'chemistry/rolebook18.py','3a53b971b30ed8e01c77ea7d9289a988de90c0516f3bf7c94ae322a4d07e39a0')
sys.path.insert(0,str(MODULE.parent/'participant_context'))
sys.path.insert(1,str(W/'chemistry'))
from rolebook18 import collect,CODES
from stability import prepared,affinity,summaries,coefficients,ordered
from conditional import terms,fit_context
from contexts import fp_scores,first_order,center,norm,scale
def provenance(day):
 j=read(P/'journal'/('horizon_historical_'+day+'.json'),JOURNAL[day])
 assert day==j['date'] and j['panel']==BANK
 assert j['source']=='8a08e99198e32881ce4925baaf7d4956150b8e218b787c2de07d6d33db71b42e'
 pin(W/'chemistry/horizon_inputs18.py',j['source'])
 assert j['work']['last_year']==int(day[:4])+2
 return j
def horizon(day,name,keys):
 j=provenance(day);ref='publication\\results\\horizon\\'+day+'\\'+name+'.npz'
 return fields(P/'results/horizon'/day/(name+'.npz'),j['files'][ref],keys)
def sources():
 j=provenance('2021_04');v=provenance('2019_11')
 assert all(j[k]==v[k]for k in ('cutoff','geometry','history','panel'))
 x=fields(A/'registry/full/axis.npz','e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad','acc seq_sha256 seq_group axis_sha256 legacy_to_row')
 assert str(x['axis_sha256'])==REV
 tr=fields(A/'registry/date/deploy/common_training.npz',BANK,'tr guard')
 assert str(tr['guard'])==GUARD
 tr=tr['tr']
 g=fields(T/'publication_guard18.npz',GUARD,'conservative_keep17 conservative_veto_chem17')
 assert g['conservative_keep17'][tr].all()
 dated=fields(T/'dated17.npz',j['cutoff'],'study_year study_sha256')
 assert str(dated['study_sha256'])==j['history']
 s=fields(S/'study.npz',j['history'],'i t doc ids')
 t=x['legacy_to_row'][s['t'][tr]];assert len(tr)==328497 and np.min(t)>=0
 doc=s['doc'][tr];i=s['i'][tr]
 ids=s['ids'];bad=np.unique(i[~g['conservative_veto_chem17'][tr]])
 assert np.array_equal(bad,[109400,109408])
 inv=np.unique(doc,return_inverse=True)[1].ravel();year=np.zeros(max(inv)+1,'i4')
 np.maximum.at(year,inv,dated['study_year'][tr]);year=year[inv]
 k=fields(T/'donor_keys.npz',j['geometry'],'conn neutral hfp scaffold')
 fp=np.load(pin(S/'prints.npy','0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'),mmap_mode='r')
 v=np.load(pin(S/'molecule.npy','72fb177ccad65a552bb91996e8cccab99d73dd69483cf1698e3894507ec6dbad'),mmap_mode='r')
 return Box(x=Box(**x),i=i,t=t,doc=doc,ids=ids,year=year,bad=bad,k=Box(**k),fp=fp,latent=v)
def archive(day,b):
 source=provenance(day);year=int(day[:4])
 f= horizon(day,'early','donors risk target cut axis')
 assert str(f['axis'])==REV and int(f['cut'])==year
 donors=f['donors'];risk=f['risk']
 prior=b.year<=year
 assert np.array_equal(np.unique(b.i[prior]),donors)
 assert np.array_equal(np.unique(b.t[prior]),np.flatnonzero(~risk))
 p=horizon(day,'episodes','queries novel first')
 ids=p['queries'][p['novel']]
 assert len(ids)==source['work']['novel_queries']
 assert np.unique(ids).size==len(ids)and not np.intersect1d(ids,donors).size
 q=b.ids[ids];d=b.ids[donors];key=b.k
 assert not np.isin(np.r_[key.conn[q],key.neutral[q]],np.r_[key.conn[d],key.neutral[d]]).any()
 assert not np.isin(key.hfp[q],key.hfp[d]).any() and not np.isin(key.scaffold[q],key.scaffold[d]).any()
 studied=(b.year>year)&(b.year<=year+2)&np.isin(b.i,ids)
 assert not np.isin(b.doc[studied],b.doc[prior]).any()and np.array_equal(np.unique(b.i[studied]),ids)
 eligible=np.setdiff1d(donors,b.bad)
 return Box(risk=risk,prior=eligible,queries=ids,all_rows=p['novel'],studies=b.doc[studied],observed=source['work'])
def library():
 d=sealed['live']['assets']
 y=fields(C/'nov2023/participants23.npz',d['participants23.npz'],'reference original neutral fp axis_sha256')
 g=fields(C/'gallery/representations.npz',d['representations.npz'],'origin molecule')
 ix=g['origin'][:,0]==0
 assert np.array_equal(g['origin'][ix,1],np.arange(3019))and str(y['axis_sha256'])==REV
 assert len(np.unique(y['reference'][:,0]))==len(np.unique(y['reference'][:,1]))==3019
 return Box(lookup=dict(y['reference']),fp=y['fp'],molecule=g['molecule'][ix],raw=y['original'].astype('S14'),neutral=y['neutral'].astype('S14'))
def dated(day,x,risk,lib):
 pub=provenance(day)
 d=C/'timeline'/day;j=read(d/'registry.json',pub['archive'])
 assert j['release']==day
 lookup={k:i for i,k in enumerate(x.acc)}
 seen=set();live=np.zeros(len(x.acc),bool);different=0;edges=set();terms=set()
 with gzip.open(pin(d/j['file'],j['sha256']),'rt',encoding='utf8')as h:
  for line in h:
   a=json.loads(line);key=a['acc'][0]
   assert key not in seen;seen.add(key)
   if key not in lookup:continue
   i=lookup[key]
   if a['sequence_sha256']!=x.seq_sha256[i]:different+=1;continue
   live[i]=True
   fields=collect(a['annotations'])
   for r,label in enumerate(CODES):
    for item in fields.get(label,()):
     code=int(item);terms.add(code)
     if code in lib.lookup:edges.add((i,lib.lookup[code],r))
 assert len(seen)==j['reviewed_human']
 assert np.array_equal(live,horizon(day,'profile','present')['present'])
 edges=np.array(sorted(edges),'i4')
 t,col,role=edges.T
 assert live[t].all()
 entities,order=np.unique(col,return_inverse=True);order=order.ravel()
 pair,back=np.unique(t.astype('i8')*len(entities)+order,return_inverse=True)
 recipient=pair//len(entities);chemical=pair%len(entities)
 flags=np.zeros((len(chemical),3),bool);flags[back.ravel(),role]=True
 rec,start,counts=np.unique(recipient,return_index=True,return_counts=True)
 h=Box(fp=lib.fp[entities],molecule=lib.molecule[entities],raw=lib.raw[entities],neutral=lib.neutral[entities],
       rec=rec,start=start,chemical=chemical,counts=counts,degree=np.bincount(chemical),flags=flags)
 assert np.all(h.degree>0)
 embargo=np.isin(x.seq_group,x.seq_group[~risk])
 ok=risk[rec]&~embargo[rec];order=np.flatnonzero(ok);order=np.random.default_rng(411028).permutation(order)
 code=chemical+len(entities)*(flags.astype('i4')@np.array([1,2,4],'i4'))
 sets=[tuple(sorted(code[i:i+n]))for i,n in zip(start,counts)]
 multiple=Counter(sets[k]for k in order)
 card=dict(rec=rec[order],counts=counts[order],same=np.array([multiple[sets[k]]for k in order]),pdb=np.zeros(len(order),int))
 z=prepared(h,card)
 assert not z.has_contact.any()and (z.counts>=3).all()and risk[z.acc].all()
 metadata=dict(rows=live.sum(),mismatch=different,edges=len(edges),roles={name:int(np.sum(role==j))for j,name in enumerate(CODES)},entities=len(entities),terms=len(terms),exposure=len(rec),profiles=len(order),
   distinct=len(multiple),unmeasured=risk.sum(),sibling_veto=(risk&embargo).sum(),eligible=len(z.acc),unique=(z.multiplicity==1).sum(),axis=REV,edge_digest=sig(edges))
 return h,z,metadata
if __name__=='__main__':
 b=sources();lib=library()
 for day in DAYS:
  r=archive(day,b)
  h,z,e=dated(day,b.x,r.risk,lib)
  print(day,e,flush=True)

