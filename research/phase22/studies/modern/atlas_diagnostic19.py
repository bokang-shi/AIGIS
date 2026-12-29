"""Disentangle target preference, within-target ranking and crossed specificity."""
from atlas_grade19 import *
import zlib,base64
from collections import defaultdict
HERE=Path(__file__).resolve().parent
AUX='c31ed7e6cef6bccd309eaabf6590012a087ab5129b2703658a3829baba506c2b'
GRADE='4613f86177dfc6c9'
SEALED='d39bd6483f20a3baddf358a40391d82018cd3baf06baae88752466abbd870640'
SCORES='9442cf50a651e7e29c23b9d7d13c4361c66c57ffbcdb8810f5a905e1201859a5'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def strata(panel,q,t):
 h=HERE/'atlas_categories.json'
 assert sha(h)==AUX and sha(panel)==PANEL
 d=read(h);assert d['panel']==PANEL
 y=decode(read(panel));data=zlib.decompress(base64.b64decode(d['data']))
 assert hashlib.sha256(data).hexdigest()==d['sha']
 n=d['n'];a,b=np.where(y&6);assert len(a)==n
 g=np.frombuffer(data,'<u2',n);typ=np.frombuffer(data,'u1',n,2*n);sc=np.frombuffer(data,'<u2',len(y),3*n)
 docs=np.zeros(y.shape,'i4');ends=docs.copy()
 docs[a,b]=g;ends[a,b]=typ
 ix=np.ix_(q,t)
 y=y[ix];a,b=np.where(y&6)
 return dict(y=y,i=a,j=b,pos=(y[a,b]&2)>0,doc=docs[ix][a,b],endpoint=ends[ix][a,b],group=sc[q])
def panels(a):
 p=a['pos'];mask=a['endpoint'];doc=a['doc'];sc=a['group'][a['i']]
 all_rows=np.ones(len(p),bool)
 good={'mixed':all_rows,'Kd':(mask&1)>0,'Ki':(mask&2)>0,'IC50':(mask&4)>0,'single_paper':doc>0,
   'same_paper_IC50':(doc>0)&((mask&4)>0),'same_paper_Kd':(doc>0)&((mask&1)>0),'same_paper_Ki':(doc>0)&((mask&2)>0)}
 for k in ['query','protein']:
  ids=a['i'if k=='query'else 'j']
  g=a['group']if k=='query'else np.arange(a['y'].shape[1])
  ordered=np.argsort(ids,kind='stable')
  blocks=np.split(ordered,1+np.flatnonzero(np.diff(ids[ordered])))
  groups=[(int(ids[v[0]]),v[p[v]],v[~p[v]])for v in blocks if 0<p[v].sum()<len(v)]
  rules=dict(good)
  if k=='protein':rules['different_scaffold']=all_rows
  for label,ok in rules.items():
   pairs=[]
   for z,l,r in groups:
    l=l[ok[l]];r=r[ok[r]]
    if not len(l)or not len(r):continue
    left=np.repeat(l,len(r));right=np.tile(r,len(l))
    if 'paper'in label:
     hit=(doc[left]==doc[right])&(doc[left]!=0)
     left=left[hit];right=right[hit]
    if label=='different_scaffold':
     hit=sc[left]!=sc[right];left=left[hit];right=right[hit]
    if len(left):pairs.append((z,left,right))
   if not pairs:continue
   counts=np.array([len(u)for _,u,v in pairs]);who=np.array([z for z,u,v in pairs])
   ix=np.concatenate([u for z,u,v in pairs]);jx=np.concatenate([v for z,u,v in pairs])
   assert p[ix].all()and (~p[jx]).all()
   yield k+'_'+label,g[who],counts,ix,jx
def rectangles(a):
 y=a['y'];i,j=a['i'],a['j'];idx=np.full(y.shape,-1,'i4');idx[i,j]=np.arange(len(i))
 ss=np.flatnonzero(((y&2)>0).any(1)&((y&4)>0).any(1));p=(y&2)>0;n=(y&4)>0
 pairs=[]
 for k,l in enumerate(ss):
  r=ss[k+1:];left=np.where(n[r]&p[l]);right=np.where(p[r]&n[l])
  both=np.intersect1d(left[0],right[0])
  for z in both:
   q=r[z];x=left[1][left[0]==z];h=right[1][right[0]==z]
   for u in x:
    for v in h:pairs.append((idx[l,u],idx[l,v],idx[q,u],idx[q,v]))
 if not pairs:return
 v=np.asarray(pairs);assert v.min()>=0
 for group,ok in [('all',np.ones(len(v),bool)),('cross_scaffold',a['group'][i[v[:,0]]]!=a['group'][i[v[:,2]]]),
                  ('same_endpoint',np.bitwise_and.reduce(a['endpoint'][v],axis=1)>0)]:
  if np.any(ok):yield group,v[ok]
def error(values,g):
 _,idx=np.unique(g,return_inverse=True);m=idx.max()+1
 if m<3:return float('nan')
 z=np.bincount(idx.ravel(),weights=values-values.mean())
 return 1.96*np.sqrt(z@z*m/(m-1))/len(values)
def run(a,models,expected):
 keys=list(models);x=np.column_stack(list(models.values())).astype('d')
 assert x.shape==(len(a['i']),len(keys))and np.isfinite(x).all()
 spans=[];rect=[];memo={}
 for label,g,n,u,v in panels(a):
  win=1+np.sign(x[u]-x[v]).astype('i4')
  successes=np.add.reduceat(win,np.cumsum(n)-n,axis=0)
  s=successes/(2*n[:,None])
  d=hashlib.sha256(np.column_stack([u,v]).astype('<i4').tobytes()).hexdigest()[:16]
  mask=np.unique(np.r_[u,v])
  for i,k in enumerate(keys):
   mu=s[:,i].mean();ci=error(s[:,i],g);dz=s[:,i]-s[:,0];rad=error(dz,g)
   if label=='query_mixed'and k in expected:
    assert len(n)==168 and abs(mu-expected[k])<1.e-8,(mu,k)
   spans.append(dict(task=label,method=k,n=len(n),clusters=len(set(g)),comparisons=len(u),source_pairs=len(mask),
     drugs=len(set(a['i'][mask])),proteins=len(set(a['j'][mask])),papers=len(set(a['doc'][mask])-{0}),order=d,auc=mu,lo=mu-ci,hi=mu+ci,
     pooled=successes[:,i].sum()/(2*n.sum()),control=keys[0],delta=dz.mean(),lo_delta=dz.mean()-rad,hi_delta=dz.mean()+rad))
  memo[label]=dict(g=g,n=n,d=d,keys=keys,successes=successes)
 for label,quad in rectangles(a):
  i,j=a['i'],a['j'];a1,b1,b2,a2=quad.T
  row=np.column_stack([i[a1],i[a2]]);col=np.sort(np.column_stack([j[a1],j[a2]]),axis=1)
  # Difference of differences. A constant target advantage cancels even with unequal drug scores.
  difference=(x[a1]-x[b1])+(x[a2]-x[b2])
  neutral=(np.abs(difference)<=1.e-10);t=.5+.5*np.sign(np.where(neutral,0,difference))
  def group(z):
   cat,u,c=np.unique(z,axis=0,return_inverse=True,return_counts=True)
   m=np.zeros((len(c),len(keys)));np.add.at(m,u.ravel(),t)
   return len(c),(m/c[:,None]).mean(0)
  nd,yq=group(row);nt,yt=group(col)
  for l,k in enumerate(keys):
   if k.startswith('background_'):assert neutral[:,l].all()
   rect.append(dict(group=label,method=k,n=len(quad),drugs=len(np.unique(row)),proteins=len(np.unique(col)),drug_pairs=nd,target_pairs=nt,
    entry=t[:,l].mean(),macro_drug_pair=yq[l],macro_target_pair=yt[l],tie=int(neutral[:,l].sum())))
 assert rect
 return spans,rect,memo
def public():
 base=Path(os.environ['XIX'])/'results/modern/atlas_v1'
 grade=base/'evaluation'/GRADE;pin=grade/'signed.json'
 assert sha(pin)==SEALED and sha(grade/'unit.npz')==read(pin)['files']['unit.npz']
 panel=Path(os.environ['XIX'])/'releases'/GRADE/'modern/atlas_panel.json'
 assert sha(base/'forecast.npz')==SCORES
 with np.load(grade/'unit.npz')as d:q=d['q'];t=d['t'];truth=d['labels']
 a=strata(panel,q,t);np.testing.assert_array_equal(a['y'],truth)
 models={};i=a['i'];j=a['j']
 with np.load(base/'forecast.npz')as d:
  assert np.array_equal(d['primary'],q)and np.array_equal(t,d['ti'][d['common']])
  idx={v:z for z,v in enumerate(d['di'])};rows=np.array([idx[v]for v in d['primary_id']])
  x=d['scores'][rows][:,d['common']];u=d['mean'][d['common']];sd=d['sd'][d['common']]
  names=list(d['names'].astype(str))
 for name in ['avg_ic50','avg_kd','avg_ki']:
  k=names.index(name);b=x[:,:,k];bg=u[:,k]
  models[name]=b[i,j]
  models['background_'+name]=bg[j]
  models['centered_'+name]=b[i,j]-bg[j]
  models['normalized_'+name]=(b[i,j]-bg[j])/sd[j,k]
  models['row_'+name]=b[i,j].astype('d')-b.mean(1,dtype='d')[i]
  models['double_'+name]=(b[i,j].astype('d')-bg[j])-b.mean(1,dtype='d')[i]
 from scipy.stats import rankdata
 models['equal_rank']=np.mean([rankdata(x[:,:,names.index(k)],axis=1)[i,j]for k in ('avg_ic50','avg_ki','avg_kd')],0)
 rows,rect,memo=run(a,models,dict(avg_ic50=.8357952906,avg_kd=.6704956233,avg_ki=.7625988359))
 d=grade/'endpoints'/os.environ['REL'];d.mkdir(exist_ok=True,parents=True)
 put(d/'group.tsv',table(rows));put(d/'rect.tsv',table(rect))
 compare=['avg_ic50','avg_kd','avg_ki','background_avg_ic50','centered_avg_ic50','equal_rank']
 index=[list(models).index(k)for k in compare]
 small={k:[v['d'],v['successes'][:,index].T.tolist()]for k,v in memo.items()}
 put(d/'scores.json',json.dumps(dict(models=compare,groups=small),separators=(',',':'))+'\n')
 rec=dict(archive=SCORES,evaluation=SEALED,program=sha(Path(__file__)),policy=sha(HERE/'ATLAS_DISCRIMINATION.md'),groups=AUX,
  job=os.environ['PBS_JOBID'],release=os.environ['REL'],files={k:sha(d/k)for k in ('rect.tsv','group.tsv','scores.json')})
 put(d/'summary.json',json.dumps(rec,sort_keys=True,indent=1)+'\n')
 for k in rec['files']:print('FILE',k,(d/k).stat().st_size,len(gzip.compress((d/k).read_bytes())))
 print('SIGNED',sha(d/'summary.json'),len(rows),len(rect))
if __name__=='__main__':public()
