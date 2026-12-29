"""Build a role-balanced, retrospective development task with auditable folds."""
from slot_compare18 import build,panel,rates,scorecard,extra,SOURCES,LEADS
from slot_utility18 import score_surface
from assay_audit18 import union_blocks,paired_ci
from paths18 import *
from types import SimpleNamespace
import gc
ARMS=('offaxis','supported_late');K=10;WIDTH=16;FOLDS=5
PIN={
'evaluation/broad_joint/registration.npz':'ce287d5b6f15889c9f10d92136c3643cdab012711f4848dacd1d161ba7e8a894',
'evaluation/broad_joint/first_study/local.npz':'9c8c2d7a1c81b6d44575933e01246afb574168184b1349692254eddb455c7612',
'evaluation/broad_joint/first_study/local.json':'423d16f0e0ed7427803916ed383ed6e0abeb84945d05cc2c79db96674d1772c8',
'publication/results/horizon/2023_05/offaxis.npz':'2ce9797fc565686be73ff2b1d90270eb552a9cdd2191fe3e83955a9e29d86699',
'publication/results/horizon/2023_05/supported_late.npz':'782f5f0249278e98b9d7af0be6de1d15076c1112a21f503c3898f708e43e1efd',
'evaluation/offaxis_identity.npz':'fa14b4d0bb8a2366457532f3a2445f5c31e3defe5c1d11165276336d22e2bebe',
'evaluation/novelty18.npz':'d281527b6402c6db58ae7d2c5d3097d6edae7152049fae50e2d4a37ab3489dc6'}
def pinned(name,*cols):
 f=R/name;assert sha(f)==PIN[name]
 return read(f,*cols)
def shard(proof,tag,f,*cols):
 rec=verified(tag,False);proof[tag]=sha(J/(tag+'.json'))
 assert rec['files'][str(f.relative_to(R))]==sha(f),f
 return read(f,*cols)
def align(tag,origin):
 ref=pinned('evaluation/broad_joint/registration.npz','sources','origin','location')
 idx=np.flatnonzero(ref['sources']==ARMS.index(tag))
 pos=ref['location'][idx]
 assert (np.diff(pos)>0).all()and np.array_equal(origin[pos],ref['origin'][idx])
 # The two controls are the only fields independently replayed without peers.
 meta='evaluation/broad_joint/first_study/local.json';assert sha(R/meta)==PIN[meta]
 d=pinned('evaluation/broad_joint/first_study/local.npz','index','original','solo','sources','origin')
 for k in ('sources','origin'):np.testing.assert_array_equal(d.pop(k),ref[k])
 assert np.array_equal(d.pop('index'),np.arange(len(ref['sources'])))
 return pos,{k:a[idx].astype('i4')for k,a in d.items()}
def merge_first(arrays,size=WIDTH):
 # Round-robin only after preserving the original 10.
 n=len(arrays[0]);rest=np.stack([x[:,:10]for x in arrays[1:]],2).reshape(n,-1)
 a=np.column_stack((arrays[0][:,:10],rest))
 j=np.argsort(a,axis=1,kind='stable');ordered=np.take_along_axis(a,j,1)
 new=np.column_stack([np.ones(n,bool),np.diff(ordered,axis=1)!=0])
 pick=np.sort(np.where(new,j,a.shape[1]),axis=1)[:,:size]
 assert (pick<a.shape[1]).all()
 y=np.take_along_axis(a,pick,1)
 assert np.array_equal(y[:,:10],arrays[0][:,:10])
 return y
def match(ids,src):
 # CPU memory bounded, including when src has more than 100 candidates.
 found=[];position=[]
 for j in range(0,len(ids),768):
  a=ids[j:j+768];b=src[j:j+768]
  u=(a[:,:,None]==b[:,None])
  found.append(u.any(2));position.append(u.argmax(2))
 return np.concatenate(found),np.concatenate(position)
def sample(a,keys,ids,names,prefix):
 ok,idx=match(ids,keys);i=np.arange(len(ids))[:,None]
 v=a[i,idx].astype('f')
 v[~ok,:]=0.
 assert np.isfinite(v).all()
 return {prefix+'.'+str(k):v[:,:,j]for j,k in enumerate(names)}|{prefix+'.available':ok}
def compact(arm):
 ix,z,v,q,risk,x,proof=build(arm)
 cov=score_surface(z,v,q,risk,x)
 r=rates(arm,ix,v,proof,True)
 positions,votes=align(arm,ix)
 n=len(positions);origin=ix[positions]
 def only(a):return a[positions]
 def trim(d):return {k:only(t)for k,t in d.items()}
 z=trim(z);v=trim(v);q=trim(q)
 first={k:only(y[0])for k,y in x.items()};del x
 first.update(votes)
 first.update(q)
 # Do not pass a member of the source panel, its sample position or
 # identifiers to a learner. All summary inputs are individual forecasts.
 global_data={**{'agreement.'+k:only(y)for k,y in cov.items()},
           **{'propensity.'+k:only(y)for k,y in r.items()if k not in ('tree_shuffled','shuffled')}}
 proof['panel']=sha(I/'evaluation'/(arm+'.npz'))
 source=shard(proof,'offer_fit_full_33517',O/'offer_scores/full_33517'/(arm+'.npz'),
               'origin','ids','logits4','logits9','query4','query9')
 assert np.array_equal(source['origin'][origin],origin)
 old=source['ids'][origin];assert not risk[old].any()
 known=merge_first([v[k]for k in ('refine','sparing','balanced')]+[old[:,:10],old[:,10:20],old[:,20:30]])
 new=merge_first([first[k]for k in ('early','original','solo','committee','empirical','shared','time_conditional')]+
                 [q['projection'][:,:10],q['standard'][:,:10],np.column_stack([votes['solo'][:,10:],q['shared'][:,2:10]])])
 assert not risk[known].any()and risk[new].all()
 flat=np.column_stack((known,new)).astype('i4')
 assert (np.diff(np.sort(flat,axis=1),axis=1)>0).all()
 grid=np.arange(flat.shape[1])[None]%WIDTH
 info={'rank':np.broadcast_to(1./(1.+grid),flat.shape),'saved':np.broadcast_to(grid<10,flat.shape)}
 # Freeze logits at the exact same snapshots on both panels.
 for t in ('4','9'):
  for j,m in enumerate(source['query'+t][origin].T):global_data['active.'+t+'.'+str(j)]=m
  u=source['logits'+t][origin]
  info.update(sample(u,old,flat,range(u.shape[2]),'active.'+t))
 del source,u
 a=shard(proof,'role_rank_cohort_93451',O/'role/cohort_93451'/(arm+'.npz'),
     'origin','ids','valid','query6','heads6','heads11','query11','candidate_columns')
 assert np.array_equal(a['origin'][positions],origin)
 for t in ('6','11'):
  for j,m in enumerate(only(a['query'+t]).T):global_data['bridge.'+t+'.'+str(j)]=m
  k=np.where(only(a['valid']),only(a['ids']),-1)
  info.update(sample(only(a['heads'+t]),k,flat,a['candidate_columns'],'bridge.'+t))
 del a
 h=pinned(f'publication/results/horizon/2023_05/{arm}.npz','ids','x','origin','cols')
 assert np.array_equal(h['origin'][origin],origin)
 pos=['fingerprint','focused','morgan','best_view','dense','mixture','near_active','near_weak','local',
              'local_fraction','soft','soft_fraction','deviation','vote','weak_contrast']
 u=h['x'][origin][:,:,[h['cols'].tolist().index(k)for k in pos]]
 info.update(sample(u,h['ids'][origin],flat,pos,'nearest'))
 for j,k in enumerate(pos):global_data['max.'+k]=u[:,:,j].max(1)
 del h,u
 all_ranks={k:v[k]for k in ('refine','balanced','sparing')}
 all_ranks.update({k:first[k]for k in ('early','committee','empirical','original','solo','shared','standard','time_conditional','projection')})
 all_ranks.update({k:z[k]for k in LEADS})
 for k,y in all_ranks.items():
  seen,rank=match(flat,y)
  info['votes.'+k]=np.where(seen,1./(rank+1.)**.72,0.)
 fields=list(info);global_names=list(global_data)
 m=np.empty((n,2*WIDTH,len(info)),'f2')
 for j,w in enumerate(info.values()):m[:,:,j]=w
 m=m.reshape(n,2,WIDTH,-1)
 g=np.stack(list(global_data.values()),1).astype('f')
 assert np.isfinite(m).all()and np.isfinite(g).all()
 saved={k:y.astype('i2')for k,y in all_ranks.items()}
 return dict(c=m,u=g,c_names=np.asarray(fields),u_names=np.asarray(global_names),ids=flat.reshape(n,2,WIDTH).astype('i2'),
  origin=origin.astype('i4'),pred=saved,proof=proof,risk=risk)


def labels(a,arm):
 d,keep,pos=panel(arm)
 pick=np.unique(d['q'][keep]);assert np.array_equal(pick,a['origin'])
 assert (a['risk'][d['t'][keep]]==(arm=='offaxis')).all()
 y=d['y'][keep];q=np.searchsorted(pick,d['q'][keep]);r=d['t'][keep]
 n=len(pick);w=np.bincount(q,weights=y,minlength=n).astype('i4')
 values=np.zeros((n,2,WIDTH,2),'i1')
 e,row,col=np.where(a['ids'][q]==r[:,None,None])
 # pair outcomes belong to one mutually exclusive list, without duplicates
 values[q[e],row,col,1-y[e].astype('i4')]=1
 assert values.sum()==len(e)and values.sum(3).max()==1
 x=read(I/'evaluation'/(arm+'.npz'),'conn','scaffold')
 h=d['report_pair'];docs=d['doc_id'][d['report_doc']]
 where=keep[h];pd=np.searchsorted(pick,d['q'][h[where]])
 tri=[(int(u),'doc:'+str(k))for u,k in zip(pd,docs[where])]
 if arm=='offaxis':tri.extend((int(u),'unknown:'+str(k))for u,k in zip(q,r))
 tri.extend((i,'mol:'+str(k))for i,k in enumerate(x['conn'][pick]))
 return dict(pairs=values,npos=w,new=np.full(n,arm=='offaxis',bool),links=tri,
     rings=x['scaffold'][pick],truth=d,keep=keep,mask=extra(arm,d,keep),key=x['conn'][pick])
def partition(a,b):
 links=a['links']+[(i+len(a['new']),k)for i,k in b['links']]
 new=np.r_[a['new'],b['new']]
 n=len(new)
 g=union_blocks(n,[i for i,k in links],[k for i,k in links],np.ones(n,bool))
 group,ix,count=np.unique(g,return_inverse=True,return_counts=True);ix=ix.ravel()
 nf=np.bincount(ix,weights=new);nd=count-nf
 major=nf/new.sum()+nd/(~new).sum()
 rng=np.random.default_rng(7369)
 order=np.lexsort((rng.random(len(group)),-major))
 mapping=np.full(len(group),-1,'i4')
 totals=np.zeros((2,FOLDS),'f')
 for i in order:
  inflation=np.asarray([nf[i]/new.sum(),nd[i]/(~new).sum()])[:,None]
  cost=((totals+inflation)**2-totals**2).sum(0)
  pick=np.argmin(cost)
  mapping[i]=pick;totals[:,pick]+=inflation[:,0]
 assert (mapping>=0).all()
 outer=mapping[ix];rings=np.r_[a['rings'],b['rings']]
 train=[];summary=[]
 for k in range(FOLDS):
  held=outer==k
  allowed=~held&~(np.isin(rings,rings[held])&(rings!=''))
  assert not np.intersect1d(ix[allowed],ix[held]).size
  assert not np.intersect1d(rings[allowed&(rings!='')],rings[held]).size
  tr_links={t for u,t in links if allowed[u]}
  assert tr_links.isdisjoint(t for u,t in links if held[u])
  train.append(allowed)
  summary.append(dict(index=k,train=int(allowed.sum()),removed=int((~held&~allowed).sum()),
    test=int(held.sum()),new=int(new[held].sum()),known=int((~new[held]).sum()),
    new_train=int(new[allowed].sum()),blocks=len(np.unique(ix[held]))))
 assert min(v['new_train'] for v in summary)>1000
 return dict(fold=outer,groups=ix.astype('i4'),training=np.stack(train),summary=summary)
def digest(x):
 return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def common():
 assert LOCAL and SCOPE=='publication'
 for name in ('offaxis_identity','novelty18'):assert sha(I/'evaluation'/(name+'.npz'))==PIN['evaluation/'+name+'.npz']
 pieces=[];truth=[]
 for arm in ARMS:
  a=compact(arm);t=labels(a,arm)
  pieces.append(a);truth.append(t)
  stamp('candidates',arm,len(a['ids']),t['pairs'][:,:,:10].sum((0,1,2)),t['pairs'].sum((0,1,2)))
 for k in ('risk','c_names','u_names'):np.testing.assert_array_equal(pieces[0][k],pieces[1][k])
 before=partition(*truth)
 for i in before['summary']:stamp('fold',i)
 def joint(tab,k):return np.concatenate([p[k]for p in tab])
 source={k:v['proof'] for k,v in zip(ARMS,pieces)}
 proof={'tables':source,'anchors':PIN,'dates':'2024-25 development outer adaptation','split':before['summary']}
 basic=dict(c_names=a['c_names'],u_names=a['u_names'],risk=a['risk'],source=proof,**before)
 for tab,keys in [(pieces,['c','u','ids','origin']),(truth,['pairs','npos','new'])]:
  for k in keys:basic[k]=joint(tab,k)
 saved={k:np.concatenate([b['pred'][k]for b in pieces])for k in a['pred']}
 basic['pred']=saved
 proof['sha']={k:digest(v)for k,v in basic.items()if isinstance(v,np.ndarray)}
 return SimpleNamespace(**basic)
if __name__=='__main__':common()

