"""Probe invariance, support assignment and masked data boundaries before consuming menus."""
from fit_field20 import *
def check():
 torch.manual_seed(2841)
 c=cfg();reg=io.pin(BANK/'registry.json',REG)
 a=io.npfile(io.verified(BANK/'anchors.npz',reg['files']['anchor']),'known row veto')
 t=np.flatnonzero(a.known);assert len(t)==N
 p=NS(**protein(dict(targets=t)))
 q=io.npfile(io.verified(BANK/'past.npz',reg['files']['past']),'target sign')
 count=np.bincount(q.target[q.sign>0],minlength=N)
 graphs,perm=geometry(p,count)
 card=io.pin(DATA/'source0.json',FILES[0])
 assert card['targets']==io.sig(t)and not card['pilot']
 with np.load(io.verified(DATA/'source0.npz',card['archive']))as f:
  batch=np.stack([np.moveaxis(f[n][:,:60,:],0,-1) for n in CHANNEL],2)
 assert (batch[:,:,:,1:3]<=batch[:,:,:,:1]).all()
 assert np.all(batch[:, :,1,9]==batch[0,:,1,9])
 # Each single-query menu and network are independent of companion examples.
 witness=[]
 for name,(signed,link,calendar)in ARMS.items():
  ids,values,fields0=selected(batch,signed,link,calendar,graphs)
  ix=np.array([8,1,8,0,34,10])
  ids2,v2,n2=selected(batch[ix],signed,link,calendar,graphs)
  np.testing.assert_array_equal(ids2,ids[ix]);np.testing.assert_array_equal(values[ix],v2)
  torch.manual_seed(42107)
  network=Competition(len(fields0))
  x=torch.from_numpy(values).float()
  y=torch.randint(-1,2,(len(x),48))
  prediction=network(x)
  loss=objective(prediction,y,signed)
  loss.backward()
  assert math.isfinite(loss.item())
  torch.nn.utils.clip_grad_norm_(network.parameters(),1.5,error_if_nonfinite=True)
  network.eval()
  with torch.no_grad():
   joint=decode(network(x),signed)
   solo=decode(network(x[:1]),signed)
   err=(joint[:1]-solo).abs().max().item()
   assert err<1.e-4
  witness.append(dict(name=name,nomination=io.sig(ids),evidence=io.sig(values),fields=len(fields0),check=err,loss=loss.item()))
 assert witness[0]['nomination']!=witness[2]['nomination'] and witness[3]['nomination']!=witness[4]['nomination']
 print('AUTHENTICATED',len(witness),max(z['check']for z in witness),flush=True)
 sub=DST/'checks';sub.mkdir(parents=True,exist_ok=True)
 print('PASSED',io.note(sub/(os.environ['PBS_JOBID']+'.json'),dict(graphs={k:io.sig(v.w)for k,v in graphs.items()},
    rows=len(batch),permutation=io.sig(perm),history_signs=True,late_outcomes=False,cases=witness,
    code={f:io.sha(HERE/f)for f in ('check_field20.py','fit_field20.py','select_field20.py','scales20.py')})),flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 with threadpool_limits(1):check()
