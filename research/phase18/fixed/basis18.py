"""Retrospective neighbourhood depth, chemistry and observation-tier basis.

All response lookup tables are built from the historical ligand registry only.
Broad target annotations remain distinct from assay observations.
"""
from chemical18 import *
from dataclasses import dataclass
CAND=32
@dataclass(frozen=True)
class Spectrum:
 name:str
 depth:int
 temp:float
 encode:bool
 @property
 def code(self):return f'{self.name}_{self.depth}_{int(self.temp)}'
def spectra():
 keep={(4,8),(12,26),(32,48),(96,14),(384,8),(384,26),(384,48)}
 standard=[Spectrum('native',k,t,(k,t)in keep)for k in (4,12,32,96,192,384)for t in (8,14,26,48)]
 rest=[Spectrum(name,K+EXTRA,temp,True)for name,temp in (
  ('adapt',0),('r2',15),('avg',25),('asym',18),('reverse',18),('max',25),('pair',18),('descriptor',18),('edit',19),('scaffold',19),('framework',19),('strict',18),('chemistry',23))]
 return standard+rest
def fixed_table():
 m=read(SOURCE,'y','raw','patid','cidx');r=m['y']
 k=r[:,0].astype('i8')*TGT+r[:,2]
 flat,inv=np.unique(k,return_inverse=True);inv=inv.ravel()
 lig,t=np.divmod(flat,TGT);observed=r[:,1]<2
 support=np.zeros((len(flat),3),'?')
 support[inv,np.where(~observed,2,r[:,3])]=1
 weak=support[:,0]&~support[:,1];pos=support[:,1]&~support[:,0];broad=support[:,2]&~support[:,:2].any(1)
 conflict=support[:,0]&support[:,1]
 assert not np.any(weak&pos)and not np.any((weak|pos)&broad)
 p0=np.zeros((len(flat),3),'f')
 for tag,axis_i in [('C',m['cidx']),('P23',len(m['raw'])+np.arange(len(m['patid'])))]:
  x=read(ASSET.outputs/'study_context'/(tag+'.npz'),'lig','t','px','year','y')
  pairs=axis_i[x['lig']].astype('i8')*TGT+x['t']
  ix=np.searchsorted(flat,pairs).clip(max=len(flat)-1)
  found=flat[ix]==pairs
  quant=found&np.isfinite(x['px']);recent=found&np.isfinite(x['year'])
  np.add.at(p0[:,0],ix[quant],np.tanh(.80*(x['px'][quant]-6.25)))
  np.add.at(p0[:,1],ix[quant],1.)
  np.maximum.at(p0[:,2],ix[recent],np.clip((x['year'][recent]-2000)/23.,0.,1.))
  log('historical responses',tag,found.sum(),quant.sum())
 dose=(p0[:,0]/p0[:,1].clip(1.))*~conflict
 recent=p0[:,2]*pos
 count=np.bincount(lig,minlength=H);scale=(count[lig]**-.49).astype('f')
 def packed(x,adj=True):
  u=np.asarray(x,dtype='f')*(scale if adj else 1.)
  z=sparse.csr_matrix((u,(lig,t)),shape=(H,TGT));z.eliminate_zeros()
  return z
 matrices={'a':packed(pos),'w':packed(weak),'b':packed(broad),'dose':packed(dose),
   'raw':packed(pos|broad,False),'recent':packed(recent),'tested':packed(pos|weak,False)}
 prior=np.bincount(t,weights=(pos+.15*broad)*scale,minlength=TGT)
 return matrices,prior.astype('f'),dict(registered_rows=len(r),pairs=len(flat),historical_ligands=len(count),
   active=int(pos.sum()),weak=int(weak.sum()),broad=int(broad.sum()),conflict=int(conflict.sum()),quantitative=int((p0[:,1]>0).sum()))
def kernel(batch,recipe):
 ids=batch['ids'];native=batch['native'];name=recipe.name
 ok=ids>=0;n,k=ids.shape
 def get(k):return np.asarray(batch[k],dtype='f')
 shift=0.;temp=recipe.temp
 if name=='native':
  valid=ok[:,:recipe.depth];s=native[:,:recipe.depth];ids=ids[:,:recipe.depth]
 else:
  valid=ok
  r2=get('r2');t=get('avg');raw=get('descriptor');same=get('plain');generic=get('generic');edit=get('coverage')
  if name=='adapt':
   s=native
   bandwidth=.48*(s[:,:1]-s[:,32:33])+.2*(s[:,32:33]-s[:,128:129])
   temp=1/np.clip(bandwidth,.025,.16)
  elif name=='r2':s=r2
  elif name=='avg':s=t
  elif name=='asym':s=.70*get('tversky')+.30*native
  elif name=='reverse':s=.70*get('reverse')+.30*native
  elif name=='max':s=.45*r2+.30*get('max')+.25*t
  elif name=='pair':s=.58*get('pairs')+.42*native
  elif name=='descriptor':s=.62*native+.18*t+.20*raw
  elif name=='edit':s=native;shift=2.7*edit+1.3*(edit>.83)
  elif name=='scaffold':s=native;shift=2.3*same
  elif name=='framework':s=native;shift=1.8*generic+.9*same
  elif name=='strict':
   # Active only when a new common attachment or scaffold match is available.
   s=.64*native+.2*t+.16*raw;valid=ok&((edit>.60)|(same>0))
  elif name=='chemistry':
   s=.50*native+.18*r2+.15*get('pairs')+.17*raw
   shift=1.3*edit+.66*same+.40*generic-.74*get('spread')
  else:raise KeyError(name)
 scores=np.where(valid,s*temp+shift,-1.e6)
 peak=scores.max(1,keepdims=True)
 w=np.where(valid,np.exp(np.minimum(0.,scores-peak)),0.)
 w/=w.sum(1,keepdims=True).clip(1.e-8)
 q,t=np.nonzero(w>0)
 return sparse.csr_matrix((w[q,t].astype('f'),(q,ids[q,t])),shape=(n,H))
def historic_ids(smoke=False):
 meta=[]
 for fold in range(4):
  r=read(OUT/f'base_{fold}.npz','ids','src')
  assert np.array_equal(r['ids']>=0,r['src']>0)
  meta.append(r['ids'])
 return meta
def pack_coordinate(inputs,novel):
 n=len(novel);keep=np.concatenate([z[:n]for z in inputs]+[novel],axis=1)
 keep.sort(1);ok=keep>=0;ok[:,1:]&=np.diff(keep,1)>0
 q,t=np.nonzero(ok);ids=keep[q,t]
 return q,ids
def feasible(x,k):
 oo=np.argpartition(-x,k-1,axis=1)[:,:k]
 return take(oo,np.argsort(-take(x,oo),axis=1,kind='stable'))
def fold_panel(mats,prior,block,q_all,t_all,ok):
 """The union is a sparse storage optimization. No model sees another fold's nominations."""
 ids=block['ids'];b=len(ids);recipes=spectra()
 prior=prior/prior.max()
 back=prior[None,:]*1.e-8
 score=np.zeros((b,TGT),'f');orders={};evidence={};nominating={};specific=np.zeros_like(score)
 nspec=sum(r.encode for r in recipes)
 # First pass votes only. Reuse sparse matrices for the per-candidate features below.
 for rec in recipes:
  w=kernel(block,rec)
  adj={k:(w@mats[k]).tocsr()for k in ('a','w','b')}
  pos=adj['a'].toarray();weak=adj['w'].toarray();broad=adj['b'].toarray()
  for key,discount,price in [('active',0.,0.),('tier',.33,.21),('all',1.,0.),('selective',.12,.66)]:
   x=pos+discount*broad-price*weak
   ranked=np.where(ok,x+back,-np.inf)
   idx=feasible(ranked,10);orders[rec.code+'__'+key]=idx.astype('i2')
  if not rec.encode:continue
  for kind in ('dose','recent','raw','tested'):
   if kind=='dose'and rec.name in ('native','r2','chemistry','edit','scaffold','strict','adapt','descriptor','avg'):adj[kind]=(w@mats[kind]).tocsr()
   if kind in ('recent','raw','tested')and rec.name in ('native','chemistry')and (rec.depth in (12,384,K+EXTRA)):adj[kind]=(w@mats[kind]).tocsr()
  for label,values in adj.items():evidence[rec.code+'_'+label]=values
  v=np.maximum(0.,pos+.25*broad-.22*weak)
  normalized=v/v.max(1,keepdims=True).clip(1.e-7)
  weight=2. if rec.name in ('chemistry','strict','edit')else 1.
  score+=weight*np.sqrt(normalized)
  if rec.name in ('chemistry','strict','edit','scaffold','framework'):specific=np.maximum(specific,normalized)
 # Actual molecular scores are absent here by design. This is an independent stage-1 source.
 total=score/nspec+.23*np.sqrt(specific)
 panel=feasible(np.where(ok,total+back,-np.inf),CAND)
 panel=np.where(take(total,panel)>0,panel,-1).astype('i2')
 # Padded -1 values are never included in the query-target feature table.
 q,t=pack_coordinate(t_all,panel)
 names=list(evidence)+['agreement','edits_best']
 values=np.empty((len(q),len(names)),dtype='f2')
 for j,x in enumerate(evidence.values()):
  seen=x[q,t]
  # CSR paired indexing returns a row matrix under SciPy and a vector for sparse arrays.
  z=np.asarray(seen).ravel().astype('f')
  values[:,j]=np.arcsinh(4000*z)
 values[:,-2]=total[q,t];values[:,-1]=specific[q,t]
 assert np.isfinite(values).all()
 return dict(q=(q+q_all).astype('i4'),t=t,names=names,x=values,panel=panel,orders=orders)
def build(smoke=False):
 disk=OUT/'edit_pool.npz'
 if smoke and not disk.is_file():
  z=metadata(True);ids,sim=aggregation_order();ref,kind,cover=join_pool(*z,ids)
  pool=chemistry(ref[:192],sim[:192],kind[:192],cover[:192],z[1],z[2],True)
 else:
  pool=read(disk)
 n=(min(len(pool['ids']),192)if smoke else N)
 inputs=historic_ids()
 masks=read(BANK/'bank_later.npz','ok')['ok']
 mats,prior,ledger=fixed_table()
 records={};names=None;allq=[];allt=[];slates=[];steps=[]
 f=OUT/'edit_basis.npy';temp=f.with_suffix('.part.npy')
 # Write consecutive packed blocks and concatenate into an exact-sized index after counting.
 size=0;header=None
 file=None
 if not smoke:
  # Reserve a standard .npy header and stream only the final evidence rows to disk.
  file=temp.open('wb');np.lib.format.write_array_header_2_0(file,dict(descr='<f2',fortran_order=False,shape=(0,0)))
  header=file.tell()
 for lo in range(0,n,320):
  s=slice(lo,min(n,lo+320));block={k:(v[s].astype('f')if v.dtype.kind=='f'else v[s])for k,v in pool.items()}
  row0=fold_panel(mats,prior,block,lo,[v[s]for v in inputs],masks)
  if names is None:names=row0['names']
  assert names==row0['names']
  allq.append(row0['q']);allt.append(row0['t']);slates.append(row0['panel']);size+=len(row0['q'])
  for key,item in row0['orders'].items():records.setdefault(key,[]).append(item)
  if file is not None:file.write(row0['x'].tobytes())
  if lo%3200==0:log('basis',lo,'rows',size,len(names),'columns',len(records),'selectors')
 if smoke:return
 file.seek(0);np.lib.format.write_array_header_2_0(file,dict(descr='<f2',fortran_order=False,shape=(size,len(names))))
 assert file.tell()==header
 file.close();temp.replace(f)
 x=np.load(f,mmap_mode='r',allow_pickle=False);assert x.shape==(size,len(names))
 q=np.concatenate(allq);t=np.concatenate(allt);panel=np.vstack(slates)
 assert (np.diff(q*TGT+t)>0).all()and q.max()==N-1
 validate(panel,masks,pad=True)
 meta=OUT/'edit_basis.npz';orders=OUT/'edit_kernel_orders.npz'
 put(meta,q=q,t=t,panel=panel,names=np.asarray(names));put(orders,**{k:np.vstack(v)for k,v in records.items()})
 done('edit_basis',[f,meta,orders],source=sha(HERE/'basis18.py'),pool=sha(disk),input=sha(SOURCE),terms=ledger,features=len(names),rows=size,proposals=int(np.sum(panel>=0)),arms=len(records))
 log('basis ready',size,len(names),round(f.stat().st_size/1.e6,2),'MB')
if __name__=='__main__':build('--smoke'in sys.argv)

