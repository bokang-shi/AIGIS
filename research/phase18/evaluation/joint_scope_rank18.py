"""Replay only the enrichment background. Inputs contain predictions, no outcomes."""
from joint_scope_inputs18 import *
import gc
import joint_context18 as context
import joint_lineage18 as lineage
import joint_context_vote18 as intervention
from joint_voter_scope18 import groups as local_groups
import series_rare_api18 as sem
os.environ['CUDA_VISIBLE_DEVICES']=''
N=47751
FROZEN=('correct','broad','exact_visible','exact_rank','exact_preserve')
def scopes(mode):return ('whole','voters')+(('component',)if mode=='mixed'else())
def equal(a,b):np.testing.assert_array_equal(a,b)
def locked(x,y,known):
 assert x.shape==y.shape and x.shape[1]==10 and x.min()>=0 and x.max()<len(known)
 mask=known[x];equal(mask,known[y]);equal(x[mask],y[mask])
 assert (np.diff(np.sort(x,axis=1),axis=1)>0).all()
def prepare(book,mode,local=False):
 def source(key):return locate(book,key,local)
 def asset(key,*fields):return read(source(key),*fields)
 frozen=asset('queries/rarity/orders.npz','origin','arm','known',*(k+'__peers_deadline'for k in ANCHORS))
 arm=frozen['arm'];known=frozen['known'];origin=frozen['origin']
 assert arm.shape==origin.shape==(N,)and arm.dtype==bool and arm.sum()==2651
 assert known.shape==(20429,)and known.dtype==bool and known.sum()==1593
 fields=('rows','peers','weights','reps','cluster')if mode=='mixed'else('rows','peers','weights','reps')
 g=asset('queries/rarity/peers.npz',*(mode+'_'+k for k in fields))
 g={k:g[mode+'_'+k]for k in fields}
 rows,p,w,reps=(g[k]for k in fields[:4])
 external=mode=='forward'
 active=np.flatnonzero(((p>=0)&(w>.33)).any(1))
 assert (len(rows),len(reps),len(active))==((24495,21066,8906)if external else(47751,42800,47677))
 assert np.all(np.diff(rows)>0)and len(np.unique(reps))==len(reps)and reps.min()>=0 and reps.max()<N
 if external:
  assert not len(np.intersect1d(rows,reps))
  mapping=np.full(N,-1,'i4');mapping[reps]=np.arange(len(reps))
  frozen=asset('queries/rarity/forward.npz')
  equal(frozen['index'],rows);equal(frozen['arm'],arm[rows]);equal(frozen['origin'],origin[rows])
 else:
  equal(rows,np.arange(N));mapping=g['cluster']
  equal(mapping[reps],np.arange(len(reps)))
 used=(p>=0)&(w>.33)
 assert np.isfinite(w).all()and (mapping[p[used]]>=0).all()
 equal(reps[mapping[p[used]]],p[used])
 pred=asset(f'results/series_context/{mode}/ranks.npz','index',*FROZEN,*ANCHORS)
 gate=asset(f'results/direct/{mode}.npz','index','joint_gate')
 equal(pred.pop('index'),rows);equal(gate.pop('index'),rows)
 if external:
  for k in ANCHORS:equal(pred[k],frozen[k])
 align=asset('queries/first_study/local.npz')
 equal(align['index'],np.arange(N));equal(align['axis_sha256'].item(),AXIS)
 equal(align['origin'],origin);equal(align['sources']==0,arm)
 orient=asset('queries/scorecard/independent.npz','orient','known')
 equal(known,orient['known'])
 early=asset(f'queries/forecasts/{mode}.npz','early_dual')['early_dual']
 assert early.shape==(N,10)
 return Row(source=source,mode=mode,arm=arm,origin=origin,known=known,rows=rows,p=p,w=w,external=external,
    active=active,reps=reps,mapping=mapping,expected=frozen,pred=pred,gate=gate['joint_gate'],early=early,
    orient=orient['orient'],first=align['original'],solo=align['solo'])
def csr(h):
 raw=np.empty((N,6,184),'i2')
 for arm in ARMS:
  take=h.arm==(arm=='offaxis');ids=h.origin[take]
  path=h.source('personal/publication/results/horizon/aggregate_'+arm+'.npz')
  with np.load(path)as f:
   equal(f['origin'][ids],ids)
   for j,k in enumerate(context.CHANNEL):
    x=f[k][ids]
    assert x.dtype.kind in 'iu'and x.min()>=0 and x.max()<20429
    raw[take,j]=x
 return context.reduce_bank(raw,h.known)
def focus(h,matrix,scope,at):
 buckets=[(h.active,np.arange(len(h.reps),dtype='i4'))]if scope=='whole'else local_groups(
  scope,h.mapping,h.reps,h.active,h.p,h.w,h.external)
 offsets=np.full(len(h.rows),-1,'i4');offsets[at]=np.arange(len(at))
 ranks={k:h.pred[k][at].astype('i2')for k in ANCHORS}
 n=len(at);count=np.zeros(n,'i4');covered=np.zeros(n,'i4')
 t=time.monotonic();done=0;step=1200
 for who,keys in buckets:
  who=who[offsets[who]>=0]
  if not len(who):continue
  dest=offsets[who];q=h.rows[who];p=h.p[who];s=h.w[who]
  used=(p>=0)&(s>.33)
  pos=np.where(used,h.mapping[p],-1)
  near=np.where(used,np.searchsorted(keys,pos),-1).astype('i4')
  equal(keys[near[used]],pos[used])
  if not h.external and scope!='voters':
   shadow=np.searchsorted(keys,h.mapping[q]).astype('i4');equal(keys[shadow],h.mapping[q])
  else:shadow=np.full(len(who),-1,'i4')
  count[dest]=len(keys)-(shadow>=0);covered[dest]+=1
  members=h.reps[keys]
  history=lineage.history(h.orient[members,0],h.orient[members,1],h.first[members],
             h.solo[members],h.known,None,control='exact')
  correct=h.pred['correct'][who];broad=h.pred['broad'][who]
  v=lineage.predict(history,correct,broad,h.early[q],h.first[q],h.solo[q],h.gate[who],near,s,shadow,batch=64)
  inputs=dict(correct=correct,broad=broad,first=h.first[q],exact_visible=v['visible'],exact_rank=v['rank'],exact_preserve=v['preserve'])
  if scope=='whole':
   for k in FROZEN:equal(h.pred[k][who],inputs[k])
  ballots,info=context.predict(matrix[q],context.reference(matrix[members]),near,s,shadow,batch=32)
  z=intervention.place(h.known,inputs,ballots,info,np.ones(len(who),bool))
  for k in ANCHORS:ranks[k][dest]=z[k]
  done+=len(who)
  if done>=step:
   print(scope,done,round(time.monotonic()-t,1),flush=True);step=done+1200
 active=((h.p[at]>=0)&(h.w[at]>.33)).any(1)
 equal(covered,active.astype('i4'));equal(count>0,active)
 if scope=='voters':equal(count,((h.p[at]>=0)&(h.w[at]>.33)).sum(1))
 for k in ANCHORS:
  old=h.pred[k][at];new=ranks[k]
  locked(old,new,h.known)
  if scope=='whole':equal(old,new)
  equal(old[~active],new[~active])
 print('completed',scope,n,done,round(time.monotonic()-t,1),flush=True)
 return {scope+'_'+k+'_base':v for k,v in ranks.items()}|{scope+'_count':count}
def semantic(h,book,at,arrays):
 from semantic_runtime18 import Transfer,torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 prefix='personal/publication/models/transfer/route_embeddings_v1/'
 files=[h.source(k)for k in book['files']if k.startswith(prefix)]
 assert len(files)==11 and len(set(x.parent for x in files))==1
 app=Transfer(files[0].parent,h.known)
 rates=read(h.source('personal/publication/models/market/rates.npz'),'site_counts','cover_standard_counts','known')
 equal(h.known,rates['known'])
 prior=sem.prepare(rates['site_counts'],rates['cover_standard_counts'])
 view=read(h.source('personal/registry/union_place/inputs.npz'),'arm','origin','shared','standard')
 equal(view['arm'],h.arm);equal(view['origin'],h.origin)
 x=view['shared'][:,:3];y=view['standard'][:,:3]
 result={k[:-5]+'_final':np.full_like(z,-1)for k,z in arrays.items()if k.endswith('_base')}
 for tag in ARMS:
  which=np.flatnonzero(h.arm[h.rows[at]]==(tag=='offaxis'))
  if not len(which):continue
  ids=h.origin[h.rows[at[which]]]
  m=read(h.source('data/'+tag+'_features.npz'),'valid','molecule')
  assert m['valid'][ids].all()
  molecule=m['molecule'][ids];del m
  f=h.source('personal/publication/results/horizon/2023_05/'+tag+'.npz')
  with np.load(f)as d:
   equal(d['origin'][ids],ids)
   bank=d['ids'][ids,:8];field=d['x'][ids,:8]
  for i in range(0,len(ids),384):
   part=slice(i,i+384);who=which[part];sub=at[who];q=h.rows[sub]
   ctx=dict(shared=x,standard=y,origin=q,group=None if h.external else h.mapping,reps=h.reps,
            peers=h.p[sub],weights=h.w[sub])
   factors=app.project(molecule[part],bank[part],field[part])
   for k,dest in result.items():
    order=arrays[k[:-6]+'_base'][who]
    dest[who]=sem.predict(order,~h.known,factors,x[q],y[q],prior,context=ctx)['peers_deadline']
  print('semantic',tag,len(ids),flush=True)
 for key,value in result.items():
  src=arrays[key[:-6]+'_base'];locked(src,value,h.known)
  equal(np.sort(src,axis=1),np.sort(value,axis=1))
  if key.startswith('whole_'):
   k=key[len('whole_'):-6];equal(h.expected[k+'__peers_deadline'][at],value)
  inactive=arrays['whole_count']==0
  equal(value[inactive],src[inactive])
 return result
def main(slot,local=False,probe=False):
 if not __debug__:raise RuntimeError('Run with assertions')
 assert not local or probe
 mode,lo,hi=span(slot);book=verify();f=log(slot,local)
 provenance=dict(mode=mode,slot=slot,lo=lo,hi=hi,axis=AXIS,code=sha(Path(__file__)),book=sha(BOOK))
 if f.exists()and not probe:
  note=load(f);assert note['source']==provenance
  pin(f.with_suffix('.npz'),note['file']);print('verified previous',slot);return
 h=prepare(book,mode,local)
 at=np.arange(lo,hi,dtype='i4')
 if probe:at=np.unique(np.r_[at[:17],at[-17:],np.flatnonzero(~np.isin(at,h.active))[:3]+lo])
 print('slot',slot,mode,lo,hi,len(at),flush=True)
 matrix=csr(h)
 arrays=dict(index=h.rows[at].astype('i4'),arm=h.arm[h.rows[at]],origin=h.origin[h.rows[at]].astype('i4'))
 for scope in scopes(mode):arrays.update(focus(h,matrix,scope,at))
 del matrix;gc.collect()
 arrays.update(semantic(h,book,at,arrays))
 hashes={k:digest(v)for k,v in arrays.items()}
 print('verified',len(arrays),mode,'whole all archived cells, direct invariant, ten distinct, silent fallback',flush=True)
 if probe:return
 out=f.with_suffix('.npz')
 save(out,arrays)
 text(f,dict(source=provenance,file=sha(out),arrays=hashes))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--slot',required=True,type=int);p.add_argument('--local',action='store_true');p.add_argument('--probe',action='store_true')
 main(**vars(p.parse_args()))

