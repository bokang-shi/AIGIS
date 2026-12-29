"""Lock full-library forecasts independently of the outcome join."""
from train18 import *
import decide18 as policy
def issue():
 assert not (J/'community_issued.json').exists()
 torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
 a=base();j=slice(a.n,None);rows=a.q['row'][j]
 pins=dict(**a.pins,trainer=sha(H/'train18.py'),architecture=sha(H/'net18.py'))
 extra={}
 for k in ['residual_decisions','residual_first']:
  verified(k);extra[k]=sha(J/(k+'.json'))
 scores=read(R/'residual/probability.npz','row','record','early__active','early__response','early__weak')
 orders=read(R/'residual/expanded.npz','row','early__conditional')
 anchor=orders['early__conditional']
 assert np.array_equal(scores['row'],rows)and np.array_equal(orders['row'],rows)
 old=np.stack([scores[k]for k in ('record','early__active','early__response','early__weak')],axis=2)
 # Verify exact original signed Independent Prediction.
 pr=np.where(np.arange(18)<10,np.arange(18)+1,14.)**(-.31)
 rec,active,response,_=old.transpose(2,0,1)
 raw=.5*(active+rec*response)*(response+.05)*pr
 chosen=np.argsort(-np.where(a.known[a.t[j]],raw,-np.inf),axis=1,kind='stable')[:,:10]
 permit=a.ok[j,None]&a.known[anchor]
 assert np.array_equal(anchor[permit],np.take_along_axis(a.t[j],chosen,axis=1)[np.arange(10)<permit.sum(1)[:,None]])
 out=dict(row=rows,reference=anchor);proposals={};graphs={};info={}
 index=torch.arange(a.n,len(a.x),device='cuda')
 for k in ('blend','sham','circle'):
  g,_,_=graph_for(a,k)
  ids=g.t[j].cpu().numpy().astype('i2')
  linked=g.active[j].any(1).cpu().numpy()
  yes=a.ok[j]&linked
  graphs[k+'_targets']=ids;graphs[k+'_valid']=yes
  def infer(kind,edge,blank=False):
   z=[]
   for seed in SEEDS:
    name=f'{kind}_{edge}_{seed}';tag='community_fit_'+name
    meta=verified(tag);info[tag]=sha(J/(tag+'.json'))
    assert meta['pins']==pins and meta['edges']==edge and meta['kind']==kind and meta['seed']==seed
    assert meta['curve'][-1]['epoch']==EPOCH and meta['shape']==a.width
    f=ROOT/'nets'/(name+'.pt')
    m=net.Joint(a.width,kind).cuda();m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    y=forecast(m,a,g,index,blank)
    z.append(y.cpu().numpy())
   return np.mean(z,axis=0)
  def add(name,y):
   stamp(name,int(yes.sum()))
   assert np.isfinite(y).all()
   legal=ids.copy()
   if name in ('solo','silent'):legal[:,18:]=-1
   choices=policy.proposals(anchor,a.known,legal,yes,y,old)
   for key,mat in choices.items():
    assert np.array_equal(mat[~yes],anchor[~yes])
    out[name+'__'+key]=mat.astype('i2')
   proposals[name]=k
  if k=='blend':
   add('solo',infer('self',k))
   ga=infer('gated',k);att=infer('attention',k)
   add('gated',ga);add('attend',att);add('joint',.5*(ga+att))
   add('silent',.5*(infer('gated',k,True)+infer('attention',k,True)))
  elif k=='circle':
   ga=infer('gated',k);att=infer('attention',k)
   add('circle',.5*(ga+att))
  else:
   add('exchange',infer('attention',k))
   add('broken',.5*(infer('gated','blend')+infer('attention','blend')))
  del g
 assert len(info)==len(SEEDS)*len(SPECS)
 f=ROOT/'forecasts.npz';h=ROOT/'candidates.npz'
 ro.compressed(f,**out);ro.compressed(h,**graphs)
 done('community_issued',[f,h],code=sha(Path(__file__)),policy=sha(Path(policy.__file__)),rules=sha(H/'DECISIONS.md'),
   plan=sha(H/'PLAN.md'),pins=pins,extra=extra,models=info,graphs=proposals)
if __name__=='__main__':
 with threadpool_limits(2):issue()
