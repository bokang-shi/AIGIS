"""All crossed rotations. No method selection or fitting on outer outcomes."""
from split18 import *
import comparison18 as replay
import transport_compare18 as transport
from tab_context18 import LAYOUT,finger
CONFIG=dict(partitions=2,small=1536,large=8192,votes=2)
def collect(z,name,seed,conditional):
 earlier,pairs,proof=transport.revised(z,name,seed,True)
 retain=['primary','static','equal_fusion','bridge_exposure_mean','conditional_observed_mean',
    'inc_plus_observed','inc_plus_both','integrated_measured_row']
 out={k:earlier[k]for k in retain}
 frozen=out['primary'if name=='bindingdb'else'integrated_measured_row']
 x=np.full((len(z['y']),len(LAYOUT)),np.nan)
 have=np.zeros(len(x),'i4');sign=finger(CONFIG)
 parts={}
 for j in range(CONFIG['partitions']):
  tag=f'cross_tab_{name}_{seed}_{j}'
  rec=verified(tag)
  assert rec['signature']==sign and rec['seed']==seed and rec['data']==name
  assert rec['source']==load(ROOT/'manifest.json')[name+'.npz']['sha256']
  assert rec['nested']==load(ROOT/'nested_inputs.json')[f'nested_{name}_{seed}.npz']['sha']
  parts[j]=rec
  proof['context'+str(j)]=sha(J/(tag+'.json'))
 for fold,r,q in cells(z,seed):
  p=O/'crossed/context'/name/str(seed)/(str(fold)+'.npz')
  assert sha(p)==parts[fold%CONFIG['partitions']]['files'][str(p.relative_to(R))]
  v=read(p)
  assert tuple(v['methods'])==LAYOUT
  assert np.array_equal(v['order'],q)and np.array_equal(v['train'],r)
  assert np.array_equal(np.sort(v['negative_labels_from']),np.sort(v['small']))
  for key in ('small','large'):
   idx=v[key]
   assert len(np.unique(idx))==len(idx)==min(len(r),CONFIG[key]) and np.isin(idx,r).all()
   exclude(z,idx,q)
  x[q]=v['prediction'];have[q]+=1
 assert (have==1).all()and np.isfinite(x).all()
 for k,v in zip(LAYOUT,x.T):
  out['context_'+k]=v
  out['mixed_'+k]=frozen+.5*v
 out['full_context']=.5*(out['context_local']+out['context_combined'])
 out['fused_context']=frozen+.5*out['full_context']
 return out,pairs,proof
def run():
 assert not LOCAL and SCOPE=='publication'
 tag='cold_tab_summary'
 if (J/(tag+'.json')).is_file():verified(tag);return
 replay.history=collect;replay.verify_score()
 results={};sources={}
 for name in TAGS:
  results[name],sources[name]=replay.run(name,True)
 root=F/'crossed'/'context'
 files=[]
 for i,k in enumerate(['summary','allocations','subgroups','cells','contrasts']):
  f=root/(k+'.tsv');table(f,[r for t in TAGS for r in results[t][i]]);files.append(f)
 done(tag,files,inputs=sources,source=sha(Path(__file__)),core=sha(ROOT/'comparison18.py'),
   transport=sha(ROOT/'transport_compare18.py'),unit='16 cells averaged equally then 6 repeated allocations',
   forecast='No transformations fitted on the excluded rows')
if __name__=='__main__':run()
