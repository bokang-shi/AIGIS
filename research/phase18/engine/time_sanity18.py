"""Compare per-molecule host re-encoding to saved CUDA nominations."""
from paths18 import *
from time_live18 import Timeline
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'registry/geometry/contact23'))
from spatial_cpu import Spatial
from projection_cpu import Projected
def compare():
 assert LOCAL and SCOPE=='publication'
 tag='timeline_cpu_compatibility'
 root=A/'geometry/contact23/verified';p=Spatial(root/'spatial/portable/sitepack.npz',strict_versions=False)
 q=Projected(p,root/'latent/projection.npz',head='cover_standard')
 clock=Timeline(O/'spatial/historical.npz',M/'timeline/inference.npz',p.support)
 records=[]
 for name in ['offaxis','supported_late']:
  slate=read(O/'timeline'/('slate_'+name+'.npz'),'origin','shared','time_conditional','shared_static','standard','projection')
  if name=='supported_late':
   wide=read(O/'timeline'/('wider_'+name+'.npz'))
   np.testing.assert_array_equal(wide['origin'],slate['origin'])
   slate.update(wide)
  ix=np.linspace(0,len(slate['origin'])-1,40,dtype=int)
  parents=read(I/'evaluation'/(name+'.npz'),'smiles')['smiles'][slate['origin'][ix]]
  fp,phys,flags=p.featurize(parents.tolist())
  assert flags['eligible'].all()
  result=clock.predict(p.score(fp,phys),q.score(fp,phys))
  for k,x in result.items():
   y=slate[k][ix,:x.shape[1]]
   report=dict(name=name,kind=k,n=x.size,changed=int((x!=y).sum()),top10=int((x[:,:10]!=y[:,:10]).sum()),
     set_changes=int((np.sort(x,axis=1)!=np.sort(y,axis=1)).any(axis=1).sum()))
   records.append(report);stamp(report)
  test=[2,7,4,2];check=clock.predict(p.score(fp[test],phys[test]),q.score(fp[test],phys[test]))
  for k,x in check.items():np.testing.assert_array_equal(x,result[k][test])
 out=F/'offer_delivery/timeline_check.tsv'
 table(out,records)
 done(tag,[out],validation=records,**clock.history)
if __name__=='__main__':compare()
