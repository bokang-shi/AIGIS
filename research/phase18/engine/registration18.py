"""Publication-vetoed inference adapters shared by the admission experiments."""
from panel18 import *
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation'))
import supported18
def query_panel(name):
 if name!='supported_late':return panel(name)
 p=supported18.panel(I,B,A/'full')
 if SCOPE=='publication':
  g=read(I/'evaluation/publication_guard18.npz','conservative_supported_late_query_keep','conservative_supported_late_pair_keep')
  assert g['conservative_supported_late_query_keep'].all()and g['conservative_supported_late_pair_keep'].all()
  ref=panel('offaxis')
  for k in ('tr','x','target','label','px','end','source','trdoc','lig'):p[k]=ref[k]
  p['pair_origin']=np.arange(len(p['q']));p['query_origin']=np.arange(len(p['ix']))
  assert not np.intersect1d(p['trdoc'],read(I/'evaluation/publication_guard18.npz','doc_index')['doc_index']).size
  assert np.isin(p['t'],np.unique(p['target'])).all()
  assert len(p['tr'])==328497 and np.array_equal(p['tr'],np.flatnonzero(read(I/'evaluation/publication_guard18.npz','conservative_keep17')['conservative_keep17'] & (axis()['legacy_to_row'][read(B/'study.npz','t')['t']]>=0)))
  p['original_source_sha']=p['source_sha']
  p['source_sha']=groupcheck(dict(p,hold=np.unique(p['t']).astype('i4')))
  assert p['source_sha']!=p['original_source_sha']
 return p
def prep(names):
 from ligands18 import search,torch
 torch.set_num_threads(TH)
 for name in names:
  p=query_panel(name)
  if name=='supported_late':p=supported18.prediction_view(p)
  stamp(summary(p));search(p,'cuda')
if __name__=='__main__':prep(sys.argv[1:]or ['supported_late'])
