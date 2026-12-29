"""Reissue all follow-up decisions as a single development experiment."""
from train18 import *
import decide18 as rules
import fusion18 as policy
def run():
 tag='community_recovery'
 assert not (J/(tag+'.json')).exists()
 parent=verified('community_issued')
 assert sha(H/'net18.py')==parent['pins']['architecture']and sha(H/'decide18.py')==parent['policy']
 assert sha(H/'train18.py')==parent['pins']['trainer']and sha(H/'issue18.py')==parent['code']
 for k,h in {**parent['models'],**parent['extra']}.items():
  assert sha(J/(k+'.json'))==h;verified(k)
 torch.set_float32_matmul_precision('highest');torch.set_num_threads(2)
 a=base();j=slice(a.n,None);idx=torch.arange(a.n,len(a.x),device='cuda')
 z=read(ROOT/'forecasts.npz','row','reference','solo__free','silent__free','gated__free','circle__free','joint__free','exchange__free')
 anchor=z['reference'];t=a.t[j];know=a.known;eligible=a.ok[j]
 assert np.array_equal(z['row'],a.q['row'][j])
 raw=read(R/'residual/probability.npz','row','record','early__active','early__response','early__weak')
 assert np.array_equal(raw['row'],z['row'])
 old=np.stack([raw[k]for k in ('record','early__active','early__response','early__weak')],axis=2)
 def infer(kind,edge,block):
  allscores=[]
  for seed in SEEDS:
   name=f'{kind}_{edge}_{seed}';mark='community_fit_'+name
   assert mark in parent['models']
   m=net.Joint(a.width,kind).cuda();m.load_state_dict(torch.load(ROOT/'nets'/(name+'.pt'),map_location='cpu',weights_only=True))
   y=forecast(m,a,g,idx,block)
   allscores.append(y.cpu().numpy())
  return np.mean(allscores,axis=0)
 out=dict(row=z['row'],reference=anchor)
 for edge in ('blend','sham','circle'):
  g,_,_=graph_for(a,edge);ids=g.t[j].cpu().numpy().astype('i2')
  yes=eligible&g.active[j].any(1).cpu().numpy()
  data=read(ROOT/'library.npz',edge,edge+'_sim')
  peer=data[edge][j]-a.n;assert peer.min()>=0
  sim=data[edge+'_sim'][j]
  if edge=='blend':
   # Both independent branches are scored for every eligible record irrespective of library.
   basic=ids.copy();basic[:,18:]=-1
   for kind in ('solo','silent'):
    post=infer('self','blend',True)if kind=='solo'else .5*(infer('gated','blend',True)+infer('attention','blend',True))
    proposals=rules.proposals(anchor,know,basic,eligible,post,old)
    predicted=proposals['free']
    assert np.array_equal(predicted[yes],z[kind+'__free'][yes])
    out[kind+'__free']=predicted
    for freeze in (0,1,3):
     out[kind+'__guard'+str(freeze)]=policy.independent(anchor,predicted,know,freeze)
   own=out['silent__free'];guard=out['silent__guard0']
  if edge=='circle':
   cases={'circle':z['circle__free']}
  elif edge=='sham':
   corrupt=infer('gated','blend',False)
   cases={'broken':rules.proposals(anchor,know,ids,yes,corrupt,old)['free'],'exchange':z['exchange__free']}
  else:
   saved=infer('gated','blend',False)
   assert np.array_equal(z['gated__free'],rules.proposals(anchor,know,ids,yes,saved,old)['free'])
   without=rules.proposals(anchor,know,basic,yes,saved,old)['free']
   cases={'gated':z['gated__free'],'limited':without,'average':z['joint__free']}
  for key,picks in cases.items():
   votes=policy.corroboration(t,peer,sim,know,picks)
   ruleset=policy.compose(anchor,own,know,picks,votes,yes)
   for field,m in ruleset.items():out[key+'__'+field]=m
   if key=='gated':
    alt=policy.compose(anchor,anchor,know,picks,votes,yes)
    for field,m in alt.items():out['reference__'+field]=m
    # A small audience alone never creates a peer of its own.
    check=policy.compose(anchor[:1],own[:1],know,picks[:1],votes[:1]*0,yes[:1]&False)
    for result in check.values():np.testing.assert_array_equal(result,guard[:1])
   stamp(key,int(np.any(ruleset['primary']!=guard,1).sum()))
  del g
 for key,m in out.items():
  if key=='row':continue
  assert np.array_equal(m[~eligible],anchor[~eligible])
  assert (np.diff(np.sort(m,1),axis=1)>0).all()and m.min()>=0
 f=ROOT/'decisions.npz';ro.compressed(f,**out)
 done(tag,[f],code=sha(Path(__file__)),policy=sha(Path(policy.__file__)),plan=sha(H/'INTEGRATION.md'),
   parent=sha(J/'community_issued.json'),eligible=int(eligible.sum()),choices=len(out)-2)
if __name__=='__main__':
 with threadpool_limits(2):run()
