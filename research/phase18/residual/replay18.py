"""Publish the private response manifest only after replay from molecular fingerprints."""
from paths18 import *
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'renewal'))
sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
import roster18 as ro
import portable18 as parent
import response_api18 as api
import torch
OUT=R/'residual'
def load_index():
 b=verified('residual_frozen')
 assert b['refresh']==sha(ro.mark('pack'))
 ro.expect('portable_replay')
 files=[OUT/'course.npz']
 for k in api.MODES:
  info=verified('residual_trees_'+k)
  for v in info['files']:files.append(R/v)
 assert len(files)==19
 data=dict(axis=20429,refresh=b['refresh'],historical=b['basis'],files={f.relative_to(OUT).as_posix():sha(f)for f in files},
      modules={Path(m.__file__).name:sha(Path(m.__file__))for m in (api.decision18,api.sign18,api.admit18)},
      coefficient=sha(J/'residual_frozen.json'),choices=api.ROUTES)
 index=OUT/'course.json'
 if index.exists():assert load(index)==json.loads(json.dumps(data))
 else:write(index,data)
 stamp('pinned',sha(index))
 return index,b['refresh']
def main():
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.set_num_threads(3);torch.set_grad_enabled(False)
 index,refresh=load_index();verified('residual_decisions')
 goal=read(OUT/'expanded.npz','row','reference',*[a+'__'+b for a,b in api.ROUTES.values()])
 ref=read(OUT/'first.npz','veto','reference');assert np.array_equal(ref['reference'],goal['reference'])
 n=len(goal['row']);z=read(ro.ROOT/'queries.npz','row','packed','slate')
 assert n==21941 and np.array_equal(z['row'][-n:],goal['row'])
 chosen=read(ro.ROOT/'proof.npz')
 def rowid(packed):
  return [hashlib.sha256(a.tobytes()).digest()for a in packed]
 loc={h:i for i,h in enumerate(rowid(z['packed'][-n:]))}
 samples=np.array([loc[h]for h in rowid(chosen['packed'])])
 assert np.array_equal(z['slate'][-n:][samples],chosen['base'])
 def apply(device,rows):
  app=parent.Updated(ro.ROOT,refresh,device)
  service=api.Response(OUT,sha(index),D/'prints.npy',app,device)
  v=z['slate'][-n:][rows];fp=z['packed'][-n:][rows]
  a,b,t,x,s=app.apply(v,fp)
  assert np.array_equal(a,goal['reference'][rows])
  forecasts,prob,veto=service.rerank(a,v,t,x,s,fp)
  np.testing.assert_array_equal(veto,ref['veto'][rows])
  stamp(device,len(a),'collisions',int(veto.sum()))
  for k,(mode,key) in api.ROUTES.items():
   diff=forecasts[k]!=goal[mode+'__'+key][rows]
   stamp(device,k,int(diff.sum()),int(diff.any(1).sum()))
   assert not diff.any(),np.where(diff.any(1))[0][:8]
  return forecasts
 a=apply('cuda',slice(None));b=apply('cpu',np.r_[samples[::-1],samples[:4]])
 fixture=OUT/'response_check.npz';ro.compressed(fixture,keys=chosen['keys'],**{k:v[samples]for k,v in a.items()})
 done('residual_service',[index,fixture],api=sha(Path(api.__file__)),code=sha(Path(__file__)),predictions=sha(J/'residual_decisions.json'),
    checked=int(n*10*len(a)),cpu=len(samples)+4,test=sha(ro.ROOT/'fixture.tsv'),repeats=4)
if __name__=='__main__':
 with threadpool_limits(3):main()
