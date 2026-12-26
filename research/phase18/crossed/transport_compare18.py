"""Use the archived equal-cell comparison contract without changing its original files."""
from split18 import *
import comparison18 as replay
previous_outputs=replay.history
def revised(z,name,seed,conditional):
 source,pairs,rec=previous_outputs(z,name,seed,True)
 retain=['primary','static','equal_fusion','bridge_exposure_mean','conditional_observed_mean',
   'inc_plus_observed','inc_plus_both','conditional_conditional_10']
 out={k:source[k]for k in retain}
 previous=source['primary'if name=='bindingdb'else'equal_fusion']
 tag='transport_'+name+'_'+str(seed)
 a,rec['balanced']=replay.receipt(R/'workstation/publication',tag,'crossed/'+tag+'.npz')
 assert np.array_equal(z['fold'],a['fold'])
 np.testing.assert_allclose(score(z,a['x']),a['metrics'],atol=1.e-9,equal_nan=True)
 for label,x in zip(a['names'],a['x'].T):
  if label=='raw':np.testing.assert_allclose(x,source['conditional_conditional_10'],atol=2.5e-5)
  if label=='primary' or label.startswith('add_'):continue
  out['alone_'+label]=x
  out['coupled_'+label]=previous+.35*x
  if label in ('plan','arithmetic','cluster','uniform','centred_mixture','measured_row'):
   # Conditional correction with the same interaction credit as the earlier
   # combination, replacing its single conditional raw term.
   out['integrated_'+label]=source['primary'if name=='bindingdb'else'equal_fusion']+.29*source['bridge_contrast_mean']+.225*x
 return out,pairs,rec
def run():
 assert not LOCAL and SCOPE=='publication'
 replay.history=revised;replay.verify_score()
 tag='cold_transport_summary'
 if (J/(tag+'.json')).is_file():verified(tag);return
 results={};sources={}
 for name in TAGS:
  results[name],sources[name]=replay.run(name,True)
 root=F/'crossed'/'transport'
 files=[]
 for i,k in enumerate(['summary','allocations','subgroups','cells','contrasts']):
  f=root/(k+'.tsv');table(f,[r for t in TAGS for r in results[t][i]]);files.append(f)
 done(tag,files,inputs=sources,source=sha(Path(__file__)),core=sha(ROOT/'comparison18.py'),
   unit='equal 16 intersections then equal six repeated allocations')
if __name__=='__main__':run()
