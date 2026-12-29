"""Adjudicate the 192 independent development cell fits on their original training prefixes."""
from space_gp18 import *
import comparison18 as replay
import transport_compare18 as transport
STORE={};TRACK=[]

def collect(z,name,seed,conditional):
 earlier,pairs,proof=transport.revised(z,name,seed,True)
 retain=['primary','static','equal_fusion','bridge_exposure_mean','conditional_observed_mean',
    'inc_plus_observed','inc_plus_both','integrated_measured_row']
 out={k:earlier[k]for k in retain}
 frozen=out['primary'if name=='bindingdb'else'integrated_measured_row']
 p0=O/'crossed/space'/(name+'.npz')
 v=read(p0,'ids','meta')
 evidence=verified('conf3d_merge',False)
 hit=evidence['files'][str(p0.relative_to(R))]
 sign=signature(name,seed,load(ROOT/'manifest.json')[name+'.npz']['sha256'],hit)
 parts={}
 for j in range(PARTS):
  tag=job(name,seed,j);rec=verified(tag)
  assert rec['spec']==sign and rec['part']==j
  parts[j]=rec
  proof['space'+str(j)]=sha(J/(tag+'.json'))
 b={k:np.full((len(z['y']),len(ARMS)),np.nan)for k in ['eta','sd','adj']}
 count=np.zeros(len(z['y']),'i4')
 for fold,r,q in cells(z,seed):
  p=cellpath(name,seed,fold)
  check_resume(p,r,q,sign)
  data=read(p);tests=load(p.with_suffix('.json'))
  assert sha(p)==parts[fold%PARTS]['files'][str(p.relative_to(R))]
  np.testing.assert_array_equal(data['perm'],permute(v['meta'],np.unique(z['drug'][r]),np.random.default_rng(2302291+seed*29+fold)))
  assert np.array_equal(data['perm'][z['drug'][q]],z['drug'][q])
  assert data['beta'].shape==(len(r),len(ARMS))and np.isfinite(data['beta']).all()
  np.testing.assert_allclose(data['eta']/np.sqrt(1.+np.pi/8*data['sd']**2),data['adj'])
  for arm,d in zip(ARMS,tests['diagnostic'],strict=True):
   assert d['gradient']<2.e-5 and np.max(np.diff(d['trace']))<1.e-8
   TRACK.append(dict(data=name,seed=seed,fold=fold,arm=arm,reference=len(r),held=len(q),
       seconds_cell=tests['wall'],iterations=d['iterations'],gradient=d['gradient'],objective=d['trace'][-1]))
  for k,x in b.items():x[q]=data[k]
  count[q]+=1
 assert (count==1).all()
 for arm,adj,eta in zip(ARMS,b['adj'].T,b['eta'].T,strict=True):
  out['gp_'+arm]=adj
  out['add_'+arm]=frozen+.35*adj
  out['mean_'+arm]=eta
 STORE[name,seed]=out
 return out,pairs,proof
def differences(name):
 base='primary'if name=='bindingdb'else'integrated_measured_row'
 heads=[(a,b)for a,b in [('first','topological'),('mean','topological'),('mean','first'),('geometry','mean'),
   ('geometry','shuffled'),('finger','additive'),('fusion','finger'),('fusion','scrambled'),('fusion','fusion_add')]]
 pairs=[(k+a,k+b)for k in ('gp_','add_')for a,b in heads]
 pairs+=[('add_'+arm,base)for arm in ARMS]+[('gp_'+arm,'mean_'+arm)for arm in ARMS]
 cols=list(dict.fromkeys(i for row in pairs for i in row))
 idx,lst=map(np.array,zip(*[(cols.index(a),cols.index(b))for a,b in pairs]))
 values=[];contrib=[]
 for seed in SEEDS:
  z,_=inputs(name,seed,False);out=STORE[name,seed]
  pred=np.column_stack([out[c]for c in cols])
  grad=np.zeros((*pred.shape,2),'d')
  for fold,r,q in cells(z,seed):
   grad[q]=replay.influence(z['y'][q],pred[q])/16.
  value=np.nanmean(score(z,pred),axis=0)
  values.append(value[idx]-value[lst]);contrib.append(grad[:,idx]-grad[:,lst])
 x=np.mean(contrib,0);arr=np.array(values)
 xy=(z['dc'].astype('i8')-int(z['dc'].min()))*(int(np.ptp(z['tc']))+1)+z['tc']
 vx,vy,vxy=[replay.scatter(k,x)for k in [z['dc'],z['tc'],xy]]
 spread=np.sqrt(np.maximum(np.maximum(vx,vy),vx+vy-vxy))*1.96
 for j,(arm,comp)in enumerate(pairs):
  row=dict(dataset=name,method=arm,comparison=comp)
  for h,k in enumerate(METRICS):
   d=arr[:,j,h]
   row[k]=d.mean();row[k+'_wins']=int(np.sum(d>0))
   if h<2:
    row[k+'_lo']=d.mean()-spread[j,h];row[k+'_hi']=d.mean()+spread[j,h]
  yield row
def run():
 assert not LOCAL and SCOPE=='publication'
 tag='cold_space_summary'
 if (J/(tag+'.json')).is_file():verified(tag);return
 replay.history=collect;replay.verify_score()
 results={};sources={};tests=[]
 for name in TAGS:
  results[name],sources[name]=replay.run(name,True)
  tests.extend(differences(name))
 root=F/'crossed'/'space_gp'
 files=[]
 for i,k in enumerate(['summary','allocations','subgroups','cells','contrasts']):
  f=root/(k+'.tsv');table(f,[r for t in TAGS for r in results[t][i]]);files.append(f)
 assert len(TRACK)==192*len(ARMS)
 for rows,k in ((TRACK,'training'),(tests,'paired')):
  f=root/(k+'.tsv');table(f,rows);files.append(f)
 done(tag,files,inputs=sources,source=sha(Path(__file__)),core=sha(ROOT/'comparison18.py'),
   gp=sha(ROOT/'space_gp18.py'),unit='16 equally weighted cells then 6 repeated allocations per data set',
   fits=len(TRACK),interpretation='development, conditional on fits and splits, no tuning of held cells')
if __name__=='__main__':run()
