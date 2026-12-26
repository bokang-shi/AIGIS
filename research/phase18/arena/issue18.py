"""Lock the 2025 Independent Prediction orders before joining outcomes."""
from compete18 import *
INIT='arena_issued'
def fill(rank,known,current,anchor=0):
 # Keep every unfamiliar seat at the original position. Occupy all remaining
 # seats in score order after removing any protected leader from eligibility.
 seat=known[current]&(np.arange(10)[None,:]>=anchor)
 valid=known[rank]
 if anchor:valid&=~(rank[:,:,None]==current[:,None,:anchor]).any(2)
 keep=valid&(valid.cumsum(1)<=seat.sum(1)[:,None])
 assert np.array_equal(keep.sum(1),seat.sum(1))
 r=current.copy();r[seat]=rank[keep]
 assert np.array_equal(known[r],known[current])
 return r
def freeze(scores,ids,short,ok):
 def first(s,ix,n):
  o=s.argsort(dim=1,descending=True,stable=True)[:,:n]
  return ix.gather(1,o).short().cpu().numpy()
 assert torch.isfinite(scores).all()
 short=torch.sort(short,dim=1).values # identical tie order in both address sets
 x=scores.masked_fill(~ok,-torch.inf)
 return first(x,ids,48),first(x.gather(1,short),ids.gather(1,short),18)
def arrive(arm,networks,a,b,d,forecasts,extra,ref):
 def post(index):
  vote=[]
  for net in networks:
   v,_=output(net,b,d,index);vote.append(model.posterior(v))
  return torch.stack(vote).mean(0)
 first=torch.arange(a.n,a.n+73,device=b.device)
 r=post(first)
 torch.testing.assert_close(post(first.flip(0)),r.flip(0),atol=3.e-5,rtol=2.e-5)
 wide=[];small=[]
 for i in torch.arange(a.n,b.n,device=b.device).split(128):
  pred=post(i)
  packs=[freeze(x,b.ids[i],b.small[i],b.valid[i])for x in pred.unbind(2)]
  wide.append(np.stack([s for s,_ in packs],axis=2))
  small.append(np.stack([s for _,s in packs],axis=2))
 full=np.concatenate(wide);short=np.concatenate(small)
 known=a.recent['known'];veto=a.veto[a.n:]
 assert (known[full[:,:,0]].sum(1)>=10).all()
 assert (np.diff(np.sort(full,axis=1),axis=1)>0).all()and full.min()>=0
 assert (np.sort(short,axis=1)==np.sort(a.narrow['real_id'][a.n:],axis=1)[:,:,None]).all()
 extra[arm]=full[:,:,0]
 for col,metric in enumerate(model.MODES):
  for name,pool in [('wide',full),('short',short)]:
   rank=pool[:,:,col]
   study=dict(fixed=fill(rank,known,ref))
   if col==0:study.update(free=rank[:,:10],lead=fill(rank,known,ref,1),tail=fill(rank,known,ref,5))
   for rule,z in study.items():
    key='__'.join([arm,name,metric,rule])
    order=np.where(veto[:,None],ref,z)
    assert (np.diff(np.sort(order,axis=1),axis=1)>0).all()and order.max()<20429 and order.min()>=0
    forecasts[key]=order
 stamp(arm,'locked',len(forecasts),int(veto.sum()),len(known),int(known.sum()))
@torch.inference_mode()
def main():
 assert LOCAL and SCOPE=='publication' and __debug__
 if (J/(INIT+'.json')).exists():
  prev=verified(INIT);assert prev['issue']==sha(Path(__file__));stamp('already present');return
 settings();a=inputs();b,info=assemble(a)
 d=examples(a,b)
 tags={'arena_bank':snap('arena_bank')}
 pins=signatures(a)
 assert verified('arena_bank')['pins']==pins
 t=read(R/'residual/expanded.npz','row','early__conditional','reference')
 row=t['row'];assert np.array_equal(row,a.data['row'][a.n:])and len(row)==21941
 ref=t['early__conditional']
 forecasts=dict(reference=ref,prior=t['reference'])
 ids=a.narrow['real_id'][a.n:]
 assert (ids[:,:,None]==ref[:,None,:]).any(1).all()
 extra=dict(row=row,known=a.recent['known'],short=ids,slate=a.data['slate'][a.n:],veto=a.veto[a.n:],
            earlier=b.base[:b.earlier],fresh=b.base[b.earlier:],adds=b.extras[a.n:])
 assert b.valid[a.n:,:len(b.base)].all()
 for arm in ARM:
  networks=[]
  for seed in SEEDS:
   stem=arm+'_'+str(seed)
   k='arena_'+stem
   rec=verified(k)
   assert rec['inputs']==pins and rec['curve'][-1]['epoch']==EPOCHS
   tags[k]=sha(J/(k+'.json'))
   net=model.Compete(arm).cuda().eval()
   net.load_state_dict(torch.load(DEST/'weights'/(stem+'.pt'),weights_only=True,map_location='cpu'))
   networks.append(net)
  arrive(arm,networks,a,b,d,forecasts,extra,ref)
 files=[DEST/'forecasts.npz',DEST/'available.npz']
 ro.compressed(files[0],row=row,**forecasts)
 ro.compressed(files[1],**extra)
 done(INIT,files,weights=tags,issue=sha(Path(__file__)),keys=list(forecasts),protected=int(extra['veto'].sum()),
      upstream=pins,rows=len(row),available=info,median_width=float(b.valid[a.n:].sum(1).median().item()))
if __name__=='__main__':
 with threadpool_limits(2):main()
