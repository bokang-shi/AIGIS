"""Lock the effect of a discrete duplicate tie-break before any distributional comparison."""
from train18 import *
import library18 as lib
import fusion18 as fuse
import decide18 as rules
def main():
 torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.set_num_threads(2);torch.set_grad_enabled(False)
 parent=verified('community_recovery')
 assert parent['policy']==sha(H/'fusion18.py') and parent['parent']==sha(J/'community_issued.json')
 original=verified('community_issued')
 assert original['policy']==sha(H/'decide18.py')
 src=read(ROOT/'decisions.npz','row','reference','reference__tail','reference__consensus')
 before=read(ROOT/'forecasts.npz','gated__free')['gated__free']
 a=base();q,raw=lib.inputs()
 j=slice(a.n,None);x=q['packed'][j];views=q['slate'][j];ids=a.t[j];n=len(ids)
 assert np.array_equal(q['row'][j],src['row'])
 token=lib.tokens(views.astype('<i2'),ids.astype('<i2'))
 u=lib.build(x,raw[j,0],raw[j,1],token)
 peer=u['blend'];sim=u['blend_sim']
 state=net.attach(ids,peer,sim,a.known)
 old=read(ROOT/'library.npz','blend','blend_sim')
 valid=a.ok[j]&state.active.any(1).cpu().numpy()
 changed=(peer!=old['blend'][j]-a.n)
 assert np.array_equal(sim,old['blend_sim'][j])
 z=read(R/'residual/probability.npz','row','record','early__active','early__response','early__weak')
 prior=np.stack([z[k]for k in ('record','early__active','early__response','early__weak')],axis=2)
 assert np.array_equal(z['row'],src['row'])
 a.x=a.x[j].contiguous();idx=torch.arange(n,device='cuda')
 results=[]
 for seed in SEEDS:
  name='gated_blend_'+str(seed)
  tag='community_fit_'+name
  verified(tag);assert original['models'][tag]==sha(J/(tag+'.json'))
  model=net.Joint(a.width,'gated').cuda();model.load_state_dict(torch.load(ROOT/'nets'/(name+'.pt'),weights_only=True,map_location='cpu'))
  results.append(forecast(model,a,state,idx).cpu().numpy())
 pool=state.t.cpu().numpy().astype('i2')
 anchor=src['reference']
 selection=rules.proposals(anchor,a.known,pool,valid,np.mean(results,0),prior)['free']
 votes=fuse.corroboration(ids,peer,sim,a.known,selection)
 decisions=fuse.compose(anchor,anchor,a.known,selection,votes,valid)
 output={k:decisions[k]for k in ('consensus','tail')}
 changes={k:int(np.any(src['reference__'+k]!=v,axis=1).sum())for k,v in output.items()}
 for key,v in output.items():assert np.array_equal(v[~changed.any(1)],src['reference__'+key][~changed.any(1)])
 assert np.array_equal(before[~changed.any(1)],selection[~changed.any(1)])
 stamp('tie changes',changed.sum(),changes)
 f=ROOT/'stable.npz'
 ro.compressed(f,row=src['row'],reference=anchor,**output,active=valid,pool=pool,gated=selection,peer=peer)
 done('community_discrete',[f],inputs=sha(J/'community_recovery.json'),graph=sha(Path(lib.__file__)),code=sha(Path(__file__)),
  distinct=int(changed.any(1).sum()),different_edges=int(changed.sum()),responses=changes,changed_gated=int(np.any(before!=selection,axis=1).sum()))
if __name__=='__main__':
 with threadpool_limits(2):main()
