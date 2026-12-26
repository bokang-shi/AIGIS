"""Out-of-group nomination and transferable pair context for the complete candidate union.
The held labels are not consulted to build, allocate, order or encode any candidate.
The six pair partitions follow the original Phase XVII nested rotation.
"""
from bench import *
import gc
from scipy.sparse import csr_matrix
from scipy.special import softmax
WIDTH=176
PAIRS=[(i,(i+1)%4)for i in range(4)]+[(0,2),(1,3)]
# Keep the independent-context features in the outer panel. No learned downstream predictions.
NATIVE=('count_pos count_neg distant_pos distant_neg local_pos local_neg morgan_pos morgan_neg '
 'local_unusual distant_unusual nearest simG simW anchor order new leader_gap prior_gap '
 'self_highgain self_highmargin self_highoppose profile_highgain profile_highmargin '
 'bio_struct_own bio_function_own bio_struct_active bio_struct_weak bio_function_active bio_function_weak '
 'contrast_plus_co contrast_plus_oppose contrast_minus_co contrast_minus_oppose contrast_swing '
 'agree conflict contact established '
 'mol_log mol_cut mol_rank mol_spread mol_condensed mol_exchange '
 'attention_dose attention_shift attention_lane attention_instability attention_spread '
 'state_dose state_shift state_lane state_instability state_spread '
 'adjust_dose adjust_shift adjust_lane adjust_instability adjust_spread '
 'graph_struct_active graph_struct_response graph_function_active graph_function_response').split()
HISTORY=('leader front prior initial first sort measured record bio guard chem drug').split()
if ON_CX3:
 WORK=Path(os.environ['WORK']);CZ=Path(os.environ['CZ']);BIO=Path(os.environ['BIO'])
 HIST=WORK/'phase17/input/historical_candidates.npz'
 VOTES=BIO/'inputs/votes_response.npz';SCORES=RUN/'inputs/fixed/scores.npz'
 CACHE=Path(os.environ['SCR'])/'fixed'
else:
 HIST=B/'historical_candidates.npz';VOTES=B/'votes_response.npz';SCORES=B/'scores.npz'
 CACHE=B/'cache'
CACHE.mkdir(parents=True,exist_ok=True)
def nested_source(j,g):
 return BIO/f'inputs/native_group{j}_fold{g}.npz' if ON_CX3 else G/f'nested/adapt_views/group{j}/fold{g}.npz'
def native(j,g):
 p=nested_source(j,g)
 if ON_CX3:
  rec=json.loads((BIO/'inputs/native.json').read_text())[p.name]
  assert rec['bytes']==p.stat().st_size and rec['sha']==sha(p)
 else:
  meta=json.loads((p.parent/'identity.json').read_text())
  assert meta['group']==j
 z=read(p,'query','ids','names','x');names=z['names'].tolist();assert len(names)==204
 assert z['x'].shape==(204,len(z['query']),72)
 sub=z.pop('x')[[names.index(k)for k in NATIVE]]
 z['x']=sub;return z
def records():
 if ON_CX3:
  r=read(BIO/'inputs/associations.npz','r')['r']
 else:
  d=R/'phase15_2026-12-19/molecular'
  y=read(d/'mapping.npz','y')['y'];rows=read(d/'w_input/observations.npz','y')['y']
  i,t,w=rows.T
  r=np.concatenate([y,np.column_stack([i+658360,np.full_like(i,3),t,1-w])]).astype('i4')
 assert r.shape==(3188201,4)and np.all(np.diff(r[:,0])>=0)and np.all(np.isin(r[:,3],[0,1]))
 return r
def registry_graph(h):
 r=records();n=int(r[:,0].max())+1
 def edges(select):
  rows=r[select];m=csr_matrix((np.ones(len(rows),'f'),(rows[:,0],rows[:,2])),shape=(n,TGT))
  m.sum_duplicates();m.data.fill(1.);return m
 plus=edges(r[:,3]==1);minus=edges(r[:,3]==0)
 conflict=minus.multiply(plus).tocsr();minus=minus-conflict;minus.eliminate_zeros()
 # For selectivity and co-activity discard an observation disputed across endpoints.
 unambig=plus-conflict;unambig.eliminate_zeros()
 a=unambig
 card=np.diff(a.indptr)+np.diff(minus.indptr)
 ratios=1/np.sqrt(np.maximum(1,card-1).astype('f'))
 weighted=a.multiply(ratios[:,None]).tocsr()
 co=(weighted.T@a).toarray().astype('f')
 de=(weighted.T@minus).toarray().astype('f')
 count=co.diagonal().copy();np.fill_diagonal(co,0.);np.fill_diagonal(de,0.)
 norm=np.sqrt((count[:,None]+1)*(count[None,:]+1))
 # Symmetric strengths and directional contrasts. Low-coverage pairs shrink to zero.
 raw={'co':co/norm,'ratio':co/(3+count[:,None]),'anti':de/(3+count[:,None]),
      'bias':(co-de)/(co+de+4),'signed':(co-.5*(de+de.T))/(co+.5*(de+de.T)+8)}
 del co,de,norm,weighted,a,unambig
 for g in ('struct','function'):
  m=csr_matrix(tuple(h[g+'_'+v]for v in ('data','indices','indptr')),shape=(TGT,TGT))
  z=m.toarray().astype('f');z=(z+z.T)*.5;np.fill_diagonal(z,0.);raw[g]=z
 assert all(np.all(np.isfinite(x))and np.all(x.diagonal()==0)for x in raw.values())
 assert all(np.allclose(raw[k],raw[k].T,atol=1.e-5)for k in ('co','signed','struct','function'))
 stats={'observations':len(r),'reference_rows':n,'record_sha':hashlib.sha256(np.ascontiguousarray(r)).hexdigest(),'active':plus.nnz,'weak_only':minus.nnz,'conflict':conflict.nnz,'co_edges':np.count_nonzero(raw['co']),'struct_edges':np.count_nonzero(raw['struct']),'function_edges':np.count_nonzero(raw['function'])}
 return raw,stats
def load_graph(h,cache=True):
 p=OUT/'reference_edges.npz';j=REPORT/'reference_edges.json'
 if cache and p.is_file()and j.is_file():
  spec=json.loads(j.read_text())
  if spec.get('features')==sha(HERE/'features.py')and spec.get('historical')==sha(HIST)and spec['files'][p.name]==sha(p):return read(p)
 data,info=registry_graph(h)
 if SLOT==1 or not ON_CX3:
  cache_keys=['co','signed','struct','function','ratio','anti','bias']
  put(p,**{k:data[k]for k in cache_keys})
  done('reference_edges',[p],features=sha(HERE/'features.py'),historical=sha(HIST),**info)
 log('registry',info)
 return data
def vote_matrix(allow_smoke=False):
 if not VOTES.is_file():
  if not allow_smoke:raise FileNotFoundError(VOTES)
  # The local shape check can run on fixed historical representatives while the reference votes are staged.
  v=read(C/'response/dice_384.npz','ids','sim')
  v={k:x[:,:128]for k,x in v.items()}
  r=records();m=int(r[:,0].max())+1
  def base(sel):
   u=r[sel];x=csr_matrix((np.ones(len(u),'f'),(u[:,0],u[:,2])),shape=(m,TGT))
   x.data.fill(1.);return x
  a=base(r[:,3]==1);b=base(r[:,3]==0);b=b-b.multiply(a)
  v.update(count=a.sum(0).A1,weakcount=b.sum(0).A1)
  nx=96;ix=v['ids'][:nx];s=v['sim'][:nx]
  q=np.repeat(np.arange(nx),128)
  out={}
  for kind,t in [('broad',12),('local',44)]:
   w=csr_matrix((np.exp(t*(s-s[:,:1])).ravel(),(q,ix.ravel())),shape=(N,m))
   out[kind]=w@a;out['weak' if t==12 else 'closeweak']=w@b
  for j in range(4):out[f'lane{j}']=out['broad']
  return v,out
 v=read(VOTES)
 assert len(v['ids'])==N and v['ids'].shape==v['sim'].shape==(N,128)
 assert np.all(np.diff(v['sim'],1,axis=1)<=0)
 out={k:csr_matrix((v[k+'_v'],v[k+'_ix'],v[k+'_ptr']),shape=(N,TGT))for k in ['broad','local','weak','closeweak','lane0','lane1','lane2','lane3']}
 return v,out
def slices(k):return [(j,p[0]if p[1]==k else p[1])for j,p in enumerate(PAIRS)if k in p]+[(k+6,k)]
def dense_mass(j):
 p=CZ/f'results/history_mass/pair{j}.npz'
 spec=json.loads((CZ/f'journal/pair_bank{j}.json').read_text())
 assert sha(p)==spec['sha']and len(spec['inputs'])==6
 return read(p)
def winner(scores,eligible,used,k,strict=False):
 keep=~used&eligible
 if strict:keep&=(scores>0)
 values=np.where(keep,scores,-np.inf)
 rank=np.argsort(-values,axis=1,kind='stable')[:,:k]
 ids=np.where(take(keep,rank),rank,-1).astype('i2')
 i,j=np.nonzero(ids>=0);used[i,ids[i,j]]=True
 return ids
def combine(q,orig,h,off,ok,graphs,v,mat,extra):
 """Append all pre-truncation pairs before offering new molecules, reference signals and co-activity."""
 n=len(q);r=np.arange(n)[:,None]
 ids=np.full((n,WIDTH),-1,'i2');src=np.zeros((n,WIDTH),'i1')
 ids[:,:72]=orig;src[:,:72]=np.where(orig>=0,np.where(np.arange(72)<32,1,np.where(np.arange(72)<46,2,3)),0)
 used=np.zeros((n,TGT+1),bool);used[r,orig]=True;used=used[:,:TGT]
 # Deduplicated raw coordinates preserve original candidate source order and exact historical values.
 idx=np.full((n,TGT),-1,'i4')
 for row,i in enumerate(q):
  ix=np.arange(off[i],off[i+1],dtype='i4');t=h['t'][ix]
  idx[row,t]=ix
  new=t[~used[row,t]&ok[t]]
  ids[row,72:72+len(new)]=new;src[row,72:72+len(new)]=4;used[row,new]=True
 start=72+np.sum(src==4,axis=1)
 assert start.max()<=WIDTH-28,start.max()
 def append(w,source):
  nonlocal start
  c=np.arange(w.shape[1])[None,:]+start[:,None]
  ids[r,c]=w;src[r,c]=np.where(w>=0,source,0)
  start=start+w.shape[1]
 broad,local,weak,closeweak=[mat[k][q].toarray()for k in ('broad','local','weak','closeweak')]
 chem_seed=np.log1p(2*broad)+.5*np.log1p(3*local)-.9*np.log1p(weak)-.33*np.log1p(closeweak)
 molecular=None
 if extra is not None:
  c=np.log(extra['chem'].clip(1.e-16));p=np.log(extra['resp'].clip(1.e-16));condition=extra['obs']+log_expit(extra['cond'])
  molecular=.42*c+.38*p+.20*condition-.25*extra['instab']-.12*extra['err']
  append(winner(molecular,ok,used,10),5)
 append(winner(chem_seed,ok,used,10,True),6)
 # Seed evidence is independent of any candidate labels; on each molecule the initial head and
 # historical chemistry together identify reference contacts before target-to-target propagation.
 hist_scores=np.where(idx>=0,.52*h['leader'][idx]+.32*h['prior'][idx]+.16*h['measured'][idx],-50.)
 seed=np.where(ok,hist_scores+.32*chem_seed,-np.inf)
 anchor=np.argsort(-seed,axis=1,kind='stable')[:,:6]
 strength=softmax(take(seed,anchor)/1.25,axis=1)
 prop=np.zeros((n,TGT),'f')
 for j in range(6):
  target=anchor[:,j]
  raw=.47*graphs['co'][target]+.24*graphs['ratio'][target]-.14*graphs['anti'][target]+.15*graphs['struct'][target]+.14*graphs['function'][target]
  prop+=strength[:,j:j+1]*raw
 append(winner(prop,ok,used,8,True),7)
 validate(ids,ok,pad=True)
 data={};valid=ids>=0
 def field(k,x):
  u=np.broadcast_to(np.asarray(x),ids.shape)
  data[k]=np.where(valid,u,0).astype('f')
 def gather(x):return take(x,ids)
 ii=gather(idx);present=ii>=0
 field('history_present',present)
 for k in HISTORY:field('old_'+k,np.where(present,h[k][ii],0.))
 for j in range(3):field('source_'+str(j),present&((h['source'][ii]&(1<<j))>0))
 field('source_probability',h['article'][q,None])
 field('support',np.log1p(h['support'][ids]))
 field('weak_support',np.log1p(v['weakcount'][ids]))
 field('ref_density',np.log1p(v['count'][ids]))
 field('ref_peak',v['sim'][q,:1]);field('ref_gap',v['sim'][q,:1]-v['sim'][q,21:22])
 for k,x in zip(('broad','local','weak','closeweak'),(broad,local,weak,closeweak)):
  field('ref_'+k,np.log1p(gather(x)))
 for i in range(4):field('ref_lane'+str(i),np.log1p(gather(mat[f'lane{i}'][q].toarray())))
 field('ref_contrast',gather(chem_seed))
 field('ref_odds',np.log(.15+gather(broad))-np.log(.15+gather(weak)))
 field('ref_focus',np.log(.08+gather(local))-np.log(.08+gather(closeweak)))
 if molecular is not None:
  field('bank_chem',gather(c));field('bank_response',gather(p));field('bank_confirmed',gather(condition))
  field('bank_reliable',gather(molecular))
  for key in ('obs','cond','err','instab'):field('bank_'+key,gather(extra[key]))
 field('expert_mass',gather(prop))
 for g,G in graphs.items():
  edge=G[anchor[:,:,None],ids[:,None,:]]
  field('context_'+g,np.sum(strength[:,:,None]*edge,axis=1))
  field('strongest_'+g,np.max(edge,axis=1))
  if g in ('co','signed','function','struct'):field('first_'+g,edge[:,0])
 for source in range(1,8):field('source_is_'+str(source),src==source)
 field('slate_order',np.where((src>0)&(src<=3),np.arange(WIDTH),-1.))
 field('seed_rank',np.where(present,gather(seed)-take(seed,anchor)[:,:1],-25.))
 return ids,src,data
def encode(q,slice_ids,native_features,*,h,off,ok,graphs,v,mat,extra):
 ids,src,data=combine(q,slice_ids,h,off,ok,graphs,v,mat,extra)
 out=[]
 for key,values in data.items():out.append((key,values))
 xx=np.zeros((len(q),WIDTH,len(data)+len(NATIVE)),'f2')
 for j,(name,values)in enumerate(out):
  xx[:,:,j]=values
 for j,name in enumerate(NATIVE):
  xx[:,:72,len(data)+j]=np.where(slice_ids>=0,native_features[j],0.)
 names=list(data)+['n_'+k for k in NATIVE]
 assert np.isfinite(xx).all()and len(names)==len(set(names))and xx.shape[2]==len(names)
 return ids,src,xx,names
def assets():
 a=read(BANK/'bank_later.npz','q','groups','fold','ok')
 h=read(HIST)
 assert np.array_equal(a['groups'],h['group'])and np.array_equal(a['q'],np.arange(N))
 assert np.unique(np.column_stack([a['groups'],a['fold']]),axis=0).shape[0]==np.unique(a['groups']).size
 assert np.all(np.diff(h['q'])>=0)and np.all(a['ok'][h['t']])
 assert np.unique(h['q'].astype('i8')*TGT+h['t']).size==len(h['q'])
 assert len(h['q'])==1630389 and int(a['ok'].sum())==2117
 off=np.r_[0,np.bincount(h['q'],minlength=N).cumsum()]
 return a,h,off
def paths(k,full):
 label=('extended_'if full else 'base_')+str(k)
 return label,CACHE/f'{label}.npy',OUT/f'{label}.npz',REPORT/f'{label}.json'
def build(k,full,smoke=False):
 assert 0<=k<4
 assert not full or ON_CX3 or smoke
 label,feat,meta,dest=paths(k,full)
 key={'code':sha(HERE/'features.py'),'common':sha(HERE/'bench.py'),'historical':sha(HIST),'votes':sha(VOTES),'slate':sha(STAGES),'grouping':sha(BANK/'bank_later.npz')}
 log(label,'start')
 if feat.exists()and meta.exists()and dest.exists()and not smoke:
  spec=json.loads(dest.read_text())
  if spec['source']==key and all(spec['files'][p.name]==sha(p)for p in (feat,meta)):
   log(label,'verified existing fold');return
 a,h,off=assets();f=a['fold'];ok=a['ok'];outer=f==k
 sl=read(STAGES,'ids')['ids']
 graphs=load_graph(h);v,mat=vote_matrix(smoke)
 log(label,'static context ready')
 meta_ids=np.full((N,WIDTH),-1,'i2');meta_src=np.zeros((N,WIDTH),'i1')
 lock=np.zeros(N,'i1');names=None;combined={};block_ids=[];rules=[]
 pending=feat.with_name(feat.name+'.part.'+str(os.getpid()))
 for j,g in slices(k):
  nt=native(j,g);q=nt['query'];ids=nt['ids'];xx=nt['x']
  assert np.array_equal(q,np.flatnonzero(f==g))
  assert np.intersect1d(a['groups'][q],a['groups'][(f!=k)&(f!=g)]).size==0
  if j<6:
   assert set(PAIRS[j])=={k,g}
  else:
   assert g==k and j==k+6 and np.array_equal(ids,sl[q])
  rules.append(dict(group=j,recipient_fold=g,exclusions=sorted(set([g,k])),rows=len(q),native=nested_source(j,g).name,sha=sha(nested_source(j,g))))
  ids_saved=[]
  if full and not smoke and j<6:
   source=dense_mass(j);positions=source.pop('ix')
   assert np.array_equal(positions,np.flatnonzero((f==g)|outer))
   assert np.array_equal(positions[f[positions]==g],q)and np.array_equal(positions[outer[positions]],np.flatnonzero(outer))
   for name,value in source.items():
    if name not in combined:combined[name]=np.zeros((outer.sum(),TGT),'f')
    combined[name]+=value[outer[positions]]/3
   block_ids.append(j)
   ridx=np.flatnonzero(f[positions]==g)
  elif full and not smoke:
   assert len(block_ids)==3 and len(combined)==6
   for name in ('chem','resp'):assert np.allclose(combined[name].sum(1),1.,atol=1.e-5)
   source=combined;ridx=np.arange(len(q))
  for start in range(0,len(q),160):
   sel=slice(start,min(len(q),start+(16 if smoke else 160)))
   keyq=q[sel];extra=None
   if full and not smoke:extra={name:value[ridx[sel]]for name,value in source.items()}
   if smoke and full:
    z=np.ones((len(keyq),TGT),'f')/ok.sum();z[:,~ok]=0
    extra=dict(chem=z,resp=z,cond=z*0,obs=np.log(z.clip(1.e-9)),err=z*0,instab=z*0)
   args=dict(h=h,off=off,ok=ok,graphs=graphs,v=v,mat=mat,extra=extra)
   newid,src,x,columns=encode(keyq,ids[sel],xx[:,sel],**args)
   if names is None:
    names=columns
    if not smoke:
     data=np.lib.format.open_memmap(pending,mode='w+',dtype='f2',shape=(N,WIDTH,len(names)))
   assert names==columns
   unchanged=np.array_equal(newid[:,:72],ids[sel])
   assert unchanged and np.all((src>0)==(newid>=0))
   for ii,qi in enumerate(keyq):
    t=h['t'][off[qi]:off[qi+1]];assert np.all(np.isin(t,newid[ii]))
   if smoke:
    x2=encode(keyq[:1],ids[sel][:1],xx[:,sel][:,:1],**args if extra is None else dict(args,extra={name:value[:1]for name,value in extra.items()}))
    np.testing.assert_array_equal(newid[:1],x2[0]);np.testing.assert_allclose(x[:1],x2[2],rtol=.002,atol=.0001)
    log(label,'smoke',j,g,x.shape,int(src.max()),float((src>0).sum(1).mean()))
    break
   data[keyq]=x;meta_ids[keyq]=newid;meta_src[keyq]=src;lock[keyq]+=1
  if full and not smoke:del source
  if not smoke:
   data.flush()
   log(label,'completed partition',j,g,len(q),round((meta_src[q]>0).sum(1).mean(),2))
  del nt,xx;gc.collect()
 if smoke:
  log(label,'smoke OK');return
 assert np.all(lock==1)and np.array_equal(meta_ids[outer,:72],sl[outer])
 validate(meta_ids,ok,pad=True)
 data.flush();del data;pending.replace(feat)
 put(meta,ids=meta_ids,src=meta_src,names=np.asarray(names),fold=f,group=a['groups'])
 done(label,[feat,meta],source=key,outer=k,full=full,units=rules,mass_groups=block_ids,feature_count=len(names),width=WIDTH,valid=int((meta_src>0).sum()),held_valid=int((meta_src[outer]>0).sum()))
 log(label,'done',meta_ids.shape,len(names),feat.stat().st_size)
if __name__=='__main__':
 full=(ON_CX3 and '--base' not in sys.argv)or '--extended'in sys.argv
 if '--all'in sys.argv:
  for k in range(4):build(k,full,'--smoke'in sys.argv)
 else:build(SLOT-1,full,'--smoke'in sys.argv)
