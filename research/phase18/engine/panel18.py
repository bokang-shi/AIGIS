"""One shared human universe. The candidate row is never a fixed-axis index."""
from paths18 import *
import functools
@functools.lru_cache(None)
def axis():
 z=common_axis(A/'full')
 assert str(z['axis_sha256'])=='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
 assert len(z['acc'])==20429 and (z['t']<0).sum()==17800
 assert (z['legacy_ok']).sum()==2117
 return z
def table_index(name):
 return {'prot0':'prot0','family1':'family1','offaxis':'offaxis','offaxis_natural':'offaxis','offaxis_bdb':'offaxis_bdb','offaxis_c34_clean':'offaxis'}[name]
def features18():
 z=axis();d=A/'full'
 p=d/'esm.npy'
 if not p.exists():
  base=common_axis(A);e=np.load(A/'esm.npy');s=read(A/'supplements.npz');m=read(d/'esm_new.npz')
  assert np.array_equal(z['acc'][:len(e)],base['acc'])
  v=np.full((len(z['acc']),3,1280),np.nan,dtype='f2');v[:len(e)]=e
  j=np.where((~z['reference'])&(z['t']>=0))[0]
  for r in j:
   k,=np.nonzero(s['acc']==z['acc'][r])[0]
   assert z['seq_sha256'][r]==s['seq_sha256'][k];v[r]=s['mean'][k]
  assert np.array_equal(z['acc'][m['row']],m['acc'])and np.array_equal(z['seq_sha256'][m['row']],m['seq_sha256'])
  v[m['row']]=m['mean']
  assert np.isfinite(v).all()
  # Same-byte atomic, reader-independent reconstruction of the verified data asset.
  probe=tmp(p)
  with probe.open('wb')as g:np.save(g,v,allow_pickle=False)
  assert sha(probe)==load(d/'esm.json')['outputs']['registry/full/esm.npy']['sha256']
  probe.replace(p)
 assert sha(p)==load(d/'esm.json')['outputs']['registry/full/esm.npy']['sha256']
 return np.load(p,mmap_mode='r')
def unique_pairs(q,t,y,n):
 # Reject discordant pairs for the binary score instead of assigning unknowns.
 k=q.astype('i8')*n+t;u,inv=np.unique(k,return_inverse=True);inv=inv.ravel()
 pos=np.bincount(inv,weights=y);neg=np.bincount(inv,weights=1-y)
 same=(pos==0)|(neg==0);v=u[same]
 return (v//n).astype('i4'),(v%n).astype('i4'),(pos[same]>0).astype('i1'),int((~same).sum())
def panel(name):
 z=axis();n=len(z['acc']);ext=name.startswith('offaxis')
 if not ext:
  s,b=split(name);tr=b['tr'];te=b['te'];ix=np.unique(s['i'][te]);tt=z['legacy_to_row'][s['t'][te]]
  ok=tt>=0
  q=np.searchsorted(ix,s['i'][te][ok]);t=tt[ok];y=s['y'][te][ok]
  doc=s['doc'][te][ok];hold=z['legacy_to_row'][b['held']];hold=hold[hold>=0]
  assert np.isin(t,hold).all()
  extra={}
 else:
  assert name in ('offaxis','offaxis_natural','offaxis_bdb','offaxis_c34_clean')
  s=read(B/'study.npz');a=read(I/'evaluation'/(name+'.npz'))
  q,t,y=[a[k]for k in ['q','t','y']];tr=np.where(a['train17'])[0];ix=np.arange(len(a['five']))
  assert np.array_equal(z['acc'][t],a['acc'])and np.all(z['t'][t]<0) and (a['frozen'].item() or name=='offaxis_bdb')
  doc=a['report_doc'];hold=np.unique(t)
  extra=dict(packed=a['five'],group=a['scaffold_group'],doc_weight=a['doc_weight'],focus=a['focus'])
  assert not np.isin(s['doc'][tr],a['omit_doc17']).any()
 tt=z['legacy_to_row'][s['t'][tr]]
 valid=(tt>=0)&~np.isin(z['legacy_seq_group'][s['t'][tr]],z['seq_group'][hold])
 raw=tr[valid];ttr=tt[valid]
 assert not np.isin(ttr,hold).any()
 lig=np.unique(s['i'][raw]);tx=np.searchsorted(lig,s['i'][raw])
 q,t,y,c=unique_pairs(q,t,y,n)
 if ext:assert c==0 and np.array_equal(q,a['q'])and np.array_equal(t,a['t'])
 # Front-end order is the sorted, unique compound/protein index, after exclusions.
 p=dict(name=name,tr=raw,x=tx.astype('i4'),target=ttr,label=s['y'][raw],px=s['px'][raw],end=s['e'][raw],source=(s['lig'][raw]>=246571).astype('i4'),trdoc=s['doc'][raw],lig=lig,ix=ix,q=q,t=t,y=y,hold=hold,doc=doc,n=n,conflicts=c,**extra)
 return publication_screen(p)if SCOPE=='publication'else p

def publication_screen(p):
 """Remove five date-discordant donor documents and late-dated queries.

 Keep the fixed candidate population, all sequence guards and original
 disjointness checks. All row indices used by the predictor are regenerated.
 This is an exclusion sensitivity, not proof of point-in-time curation.
 """
 name=p['name']
 key=I/'evaluation/publication_guard18.npz'
 assert sha(key)=='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
 z=read(key)
 s=read(B/'study.npz','doc','i')
 d=z['conservative_keep17']
 assert d.sum()==328529 and np.array_equal(~d,np.isin(s['doc'],z['doc_index']))
 ok=d[p['tr']];uid=p['lig'][p['x']][ok]
 out=dict(p)
 for k in ('tr','target','label','px','end','source','trdoc'):out[k]=p[k][ok]
 out['lig'],ix=np.unique(uid,return_inverse=True);out['x']=ix.ravel().astype('i4')
 assert np.array_equal(out['lig'][out['x']],s['i'][out['tr']]) and not np.isin(out['trdoc'],z['doc_index']).any()
 stem='conservative_'+name
 qkeep=z[stem+'_query_keep'];pair=z[stem+'_pair_keep'];rr=z[stem+'_report_keep']
 assert len(qkeep)==len(p['ix']) and len(pair)==len(p['q'])
 assert np.all(qkeep[p['q'][pair]])
 back=np.flatnonzero(qkeep)
 out['query_origin']=back;out['pair_origin']=np.flatnonzero(pair)
 out['q']=np.searchsorted(back,p['q'][pair]).astype('i4')
 for k in ('t','y','focus'):
  if k in p:out[k]=p[k][pair]
 for k in ('ix','packed','group','doc_weight'):
  if k in p:out[k]=p[k][back]
 if 'packed'in out:
  out['ix']=np.arange(len(back),dtype='i8')
  out['doc']=p['doc'][rr];out['hold']=np.unique(out['t'])
 else:
  held=read(I/'evaluation'/(name+'_held.npz'),'ix','q','t','y','report_doc','report_pair')
  for k in ('ix','q','t','y'):assert np.array_equal(p[k],held[k])
  out['doc']=held['report_doc'][rr & pair[held['report_pair']]]
 if name.startswith('offaxis'): assert len(out['tr'])==(326361 if name=='offaxis_bdb'else 328497)
 assert not np.intersect1d(axis()['seq_group'][out['target']],axis()['seq_group'][out['hold']]).size
 out['registration_guard']=sha(key)
 return out

def five(p):
 f=D/'prints.npy'
 assert sha(f)=='0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'
 a=np.load(f,mmap_mode='r');assert a.shape==(240092,5,256)and a.dtype==np.uint8
 return a[p['lig']],(p['packed'] if 'packed' in p else a[p['ix']])
def groupcheck(p):
 h=hashlib.sha256()
 for k in ('lig','ix','target','tr','x','label','t','q','y','hold'):
  x=p[k];h.update(k.encode());h.update(x.tobytes())
 return h.hexdigest()
def summary(p):
 return dict(panel=p['name'],axis=str(axis()['axis_sha256']),source_sha=groupcheck(p),size=p['n'],queries=len(p['ix']),positives=int(p['y'].sum()),positive_queries=len(np.unique(p['q'][p['y']==1])),weak=int((1-p['y']).sum()),conflicts=p['conflicts'],train_rows=len(p['x']),train_ligands=len(p['lig']),train_proteins=len(np.unique(p['target'])),held_proteins=len(p['hold']),test_proteins=len(np.unique(p['t'])),test_studies=len(np.unique(p['doc'])))
if __name__=='__main__':
 for name in ('prot0','family1','offaxis','offaxis_natural'):
  p=panel(name);print(summary(p),flush=True)
 print('esm',features18().shape)
