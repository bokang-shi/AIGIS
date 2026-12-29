"""Late development readout for the role model. Does not participate in fitting."""
from atlas_assess18 import population,performance
from role_decide18 import decisions,choose
from role_data18 import *
import csv
def measured(name,s,quick=False):
 y,m=population(name)
 rows=s['origin']
 assert len(np.unique(rows))==len(rows)and (np.diff(rows)>0).all()
 n=PANELS_LATE[name][1];ids=s['ids'];valid=s['valid']
 back=np.full(n,-1,'i4');back[rows]=np.arange(len(rows))
 keep=back[y['q']]>=0
 met={'identity':m.get('identity',m['date'])&keep}
 if name=='offaxis':met['hard']=m['hard']&keep
 q=back[y['q']];tr=y['t'];active=y['y']==1
 results=[]
 for kind,mask in met.items():
  h=((ids[q]==tr[:,None])&valid[q]).any(1)
  stamp(name,kind,'ceiling',int((h&active&mask).sum()),int((h&~active&mask).sum()),'queries',len(np.unique(q[h&active&mask])))
 R=decisions(s)
 for label,z in R.items():
  out=np.zeros((n,10),'i4');out[:]=np.arange(10);out[rows]=z
  for kind,mask in met.items():
   g,_,_=performance(y,mask,out)
   results.append(dict(name=name,scope=kind,rule=label,**g))
 return results
def summarize(model):
 tag='role_rank_'+model
 m=verified(tag,False);res=[];sums=[]
 for name in ['offaxis','supported_late']:
  f=O/'role'/model/(name+'.npz')
  assert sha(f)==m['files'][str(f.relative_to(R))]
  s=read(f);assert str(s['proof'])==PROOFS[name]
  rows=measured(name,s);res.extend(rows)
  sums.append({g['rule']:g for g in rows if g['scope']=='identity'})
 f=F/'role'/(model+'.tsv')
 table(f,res)
 for label in sums[0]:
  if label.startswith(('order_','balanced_','blend_','supported_','discovery_'))or label.endswith('_11'):
   def row(j):
    r=sums[j][label];return '{:.5f} {}/{}'.format(r['map10'],r['active_hits'],r['weak_hits'])
   print(label,row(0),row(1),flush=True)
 done('role_metrics_'+model,[f],models=sha(J/(tag+'.json')),source=sha(Path(__file__)),decision=sha(Path(__file__).with_name('role_decide18.py')))
if __name__=='__main__':
 for label in sys.argv[1:]:
  if (J/('role_metrics_'+label+'.json')).is_file():verified('role_metrics_'+label)
  else:summarize(label)

