"""Compare the graph implementation with all locked orders and challenge supplied-library behavior."""
from paths18 import *
from threadpoolctl import threadpool_limits
import portable_graph18 as policy
import torch
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/p)for p in ('renewal','residual')]
sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
import response_api18 as api
import portable18 as portable
import roster18 as ro
import library18 as lb
DEST=R/'community'
SIGNED=R/'residual'
def write_manifest():
 h=verified('community_recovery');base=verified('community_issued')
 assert h['parent']==sha(J/'community_issued.json')and h['policy']==sha(H/'fusion18.py')
 assert base['policy']==sha(H/'decide18.py')and base['pins']['architecture']==sha(H/'net18.py')
 x=verified('residual_service')
 assert sha(Path(api.__file__))==x['api']
 old=ro.expect('pack');ro.expect('history')
 registry=read(ro.ROOT/'update.npz')
 recent=read(ro.ROOT/'memory.npz')
 addresses={}
 for name in ('targets','reference','packed','known'):
  np.testing.assert_array_equal(recent[name],registry[name]);addresses[name]=policy.checkvec(recent[name])
 history=DEST/'recent_signs.npz'
 if history.exists():assert np.array_equal(registry['labels'],read(history)['sign'])
 else:ro.compressed(history,sign=registry['labels'])
 weights=[]
 for i in (97103,377779,732301):
  stage='community_fit_gated_blend_'+str(i);info=verified(stage)
  assert sha(J/(stage+'.json'))==base['models'][stage]and info['shape']==63
  weights.append('nets/gated_blend_'+str(i)+'.pt')
 pins={name:sha(DEST/name)for name in [*weights,history.name]}
 note=dict(signed=sha(SIGNED/'course.json'),refresh=sha(ro.mark('pack')),support=addresses['known'],addresses=addresses,
  features=63,weights=weights,sources=pins,modules=policy.specification(),code=sha(Path(policy.__file__)),known_until=2023,
  recent=2024,catalogue=20429,development=True,issue=sha(J/'community_discrete.json'))
 index=DEST/'consensus_stable.json'
 if index.exists():assert load(index)==note
 else:write(index,note)
 return index,history,note
def main():
 torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.set_num_threads(2);torch.set_grad_enabled(False)
 index,history,meta=write_manifest()
 stamp('frozen',sha(index))
 q,raw=lb.inputs()
 verified('community_discrete')
 ref=read(DEST/'stable.npz')
 eligible=read(ro.ROOT/'neighbour.npz','real_id')['real_id'][-len(ref['row']):]
 assert np.array_equal(ref['row'],read(DEST/'forecasts.npz','row')['row'])
 n=len(ref['row'])
 assert np.array_equal(q['row'][-n:],ref['row'])and n==21941
 x=read(ro.ROOT/'proof.npz')
 signed=read(SIGNED/'response_check.npz')
 def engines(device):
  app=portable.Updated(ro.ROOT,meta['refresh'],device)
  service=policy.capture(api.Response)(SIGNED,meta['signed'],D/'prints.npy',app,device)
  graph=policy.Consensus(DEST,sha(index),app,meta['signed'],device)
  assert not app.db['labels'].any()and np.count_nonzero(graph.adapter.db['labels'])==24949
  return service,graph
 service,g=engines('cuda')
 z=g.apply(service,q['slate'][-n:],q['packed'][-n:],raw[-n:,0],raw[-n:,1])
 np.testing.assert_array_equal(z.ids,eligible)
 np.testing.assert_array_equal(z.peers,ref['peer'])
 np.testing.assert_array_equal(z.selected,ref['pool'])
 np.testing.assert_array_equal(z.linked,ref['active'])
 totals={}
 for key,test,gold in [('gated',z.picks,ref['gated']),('independent',z.orders['independent'],ref['reference']),
     ('tail',z.orders['tail'],ref['tail']),('consensus',z.orders['consensus'],ref['consensus'])]:
  stamp(key,'positions',test.size,'differences',(test!=gold).sum())
  np.testing.assert_array_equal(test,gold)
  totals[key]=int(test.size)
 del service,g
 svc,cpu=engines('cpu')
 def sample(order):
  return cpu.apply(svc,*[x[k][order]for k in ('base','packed','conn','neutral')])
 idx=np.arange(len(x['keys']))
 h=sample(idx)
 np.testing.assert_array_equal(h.orders['independent'],signed['recovery'])
 for i in (idx[::-1],np.r_[idx,idx[:6]],np.array([3]),np.array([4,4,4])):
  trial=sample(i)
  for key in h.orders:
   goal=h.orders[key][i]if len(i)>=len(idx)else h.orders['independent'][i]
   np.testing.assert_array_equal(trial.orders[key],goal)
 # Explicitly add an unrelated molecule to a linked library.
 bank=q['packed'][-n:]
 v=bank[:,0];bits=torch.as_tensor(np.unpackbits(v,axis=1),device='cuda',dtype=torch.float32)
 a=bits@bits[:64].T
 density=bits.sum(1);r=(a/(density[:,None]+density[:64][None]-a).clamp_min(1.)).cpu().numpy()
 checks=[]
 for i in range(64):
  links=np.flatnonzero((r[:,i]>.50)&(r[:,i]<.99))
  if len(links)<4:continue
  side=np.r_[i,links[:4]]
  counts=bits[side.tolist()].sum(1)
  b=bits@bits[side.tolist()].T
  sims=b/(density[:,None]+counts[None]-b).clamp_min(1.)
  far=int(sims.max(1).values.argmin().item())
  assert sims[far].max()<.33
  def apply(ss):
   return cpu.apply(svc,q['slate'][-n:][ss],bank[ss],raw[-n:,0][ss],raw[-n:,1][ss])
  w=apply(side);f=apply(np.r_[side,far])
  assert w.linked.any()and not f.linked[-1]
  for key,u in w.orders.items():np.testing.assert_array_equal(f.orders[key][:-1],u)
  checks.append((i,side.tolist(),far,float(sims[far].max())))
  break
 assert len(checks)
 proofs=DEST/'smoke.npz'
 sample_data=dict(query=x['keys'],linked=h.linked,**h.orders)
 if proofs.exists():
  for k,v in read(proofs).items():np.testing.assert_array_equal(v,sample_data[k])
 else:ro.compressed(proofs,**sample_data)
 done('community_portable',[history,index,proofs],raw=sha(ro.ROOT/'fixture.tsv'),source=sha(Path(__file__)),
  api=sha(Path(policy.__file__)),manifest_sha=sha(index),fixture=sha(proofs),tested=totals,n=n,linked=int(z.linked.sum()),cpu=len(idx),
  duplicate_checks=6,singleton=True,absent=checks,raw_changed={k:int((v!=h.orders['independent']).any(1).sum())for k,v in h.orders.items()})
if __name__=='__main__':
 with threadpool_limits(2):main()
