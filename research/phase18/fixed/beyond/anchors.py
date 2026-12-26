"""Within-query conditioning of each candidate on its competing receivers.
The native rank is computed identically in historical replay and fresh scoring.
No dependence on another query, source label or query endpoint at inference.
"""
from readout import Gallery, LABELS, GRID, SCHEMA, WIDTH, ANCHORS
from scipy.special import expit
import numpy as np
W=WIDTH
VIEWS=('native','support','prior','programme','local','binary','null0','null1','null2')
L,R=np.triu_indices(W,1)
NODES=np.arange(W)
DEG=len(L)
def teacher(values):
 # Fixed order from completion_roles18. Existing full nominations are not
 # regenerated or learned from the calibration panel.
 original=.46*values['order']+.28*values['anchor']+.15*values['prior']+.11*values['leader']
 chem=.48*values['mol_log']+.29*values['adjust_log']+.23*values['attention_log']
 return .76*original+.24*chem
def native_position(ids,data):
 supplied={name:np.asarray(data(name),dtype='f4')for name in ANCHORS}
 assert all(z.shape==ids.shape and np.isfinite(z).all()for z in supplied.values())
 score=teacher(supplied)
 rank=np.argsort(-np.where(ids>=0,score,-1.e20),axis=1,kind='stable')[:,:W]
 proposed=np.take_along_axis(ids,rank,axis=1)
 assert (proposed>=0).all() and (np.diff(np.sort(proposed,axis=1),axis=1)>0).all()
 return proposed,np.stack([np.take_along_axis(supplied[key],rank,1)for key in ANCHORS],axis=2)
def baseline(values):
 assert values.shape[1:]==(W,len(ANCHORS))
 z={k:values[:,:,i]for i,k in enumerate(ANCHORS)}
 score=teacher(z)
 assert (np.diff(score,axis=1)<=1.e-4).all()
 names=['native_'+tag for tag in ANCHORS];seq=np.arange(W,dtype='f')
 extra=[np.broadcast_to(v,(len(values),W))for v in (np.log1p(seq),1./(1+seq),seq==0,
         score[:,:1]-score[:,1:2],score[:,:1]-score[:,9:10])]
 names+=['log_position','reciprocal','winner','duel_margin','coverage_margin']
 extra.extend([score,score-score[:,:1],np.maximum(0.,score-score[:,:1]+.70)])
 names+=['ranked','deficit','similar_to_first']
 for key in ('first','record','order','local_pos','local_neg','leader'):
  extra.append(z[key]-z[key][:,:1]);names.append('relative_'+key)
 x=np.concatenate([values,np.stack(extra,axis=2).astype('f')],axis=2)
 assert x.dtype==np.float32 and np.all(np.isfinite(x)) and x.shape[2]==len(names)
 return x,names
def addressed(g,rows,ids):
 at=g.ids(rows[:,None],ids[:,L],ids[:,R])
 present=at>=0
 values=np.ascontiguousarray(g.bank[:,at.clip(0)].transpose(1,2,0)).astype('f')
 values[~present]=0.;values/=GRID
 return values,present
def pair_fields(q,ids,hits):
 # All arrays are (batch, W choose 2) at this step. Symmetrize using
 # actual protein codes and oriented endpoints after retrieval.
 n=len(q)
 ix=ids[:,L]<ids[:,R]
 weight=np.zeros((n,W,W),'f')
 def edges(a,b=None):
  x=np.zeros_like(weight)
  x[:,L,R]=a if b is None else np.where(ix,a,b)
  x[:,R,L]=a if b is None else np.where(ix,b,a)
  return x
 exist=edges(hits.astype('f'))
 def plain(name):return edges(q[:,:,SCHEMA.index(name)])
 peak=plain('peak');second=plain('next');concentration=plain('concentration')
 strength=exist*(.2+.8*expit(12.*(peak-.36)))*(.75+.25*(1.-concentration))
 # Anchor weight is larger for leading targets and chemically closer
 # joint assays. Suppressed or absent edges carry zero exposure.
 lead=np.arange(1,W+1,dtype='f')[None,None,:]
 common=strength/np.sqrt(lead)
 mass=common.sum(2)
 z=common/mass.clip(.001)[:,:,None]
 firm=common*expit(13.*(peak-.425))/lead
 w=firm/firm.sum(2).clip(.001)[:,:,None]
 pair_count=exist.sum(2)
 def info(name,mean=True):return (plain(name)*z).sum(2)if mean else plain(name).max(2)
 cols=dict(shared=pair_count,none=pair_count==0,first=exist[:,:,0],same_first=peak[:,:,0],
   strength=strength.sum(2),mean=(z*peak).sum(2),most=peak.max(2),second=second.max(2),
   focus=(concentration*z).sum(2),quantitative=info('quantitative'),program_mean=info('mean'),
   programme_weight=z.max(2),dominant=(w*peak).sum(2),score_strength=mass)
 def project(y):return (y*z).sum(2)
 def anchored(y):return (y*w).sum(2)
 # Weighted graph least squares tries to reconcile direct and indirect
 # selectivity comparisons. A fixed ridge anchors disconnected components.
 lap=-strength.copy()
 lap[:,NODES,NODES]=.75+strength.sum(2)
 inv=np.linalg.inv(lap)
 assert np.isfinite(inv).all()
 def solve(edges0):
  rhs=(edges0*strength).sum(2)
  return (inv@rhs[:,:,None])[:,:,0]
 def mode(name):
  spec='local'if name=='binary'else name
  def col(k):return q[:,:,SCHEMA.index(spec+'_'+k)]
  prob=edges(col('a'),col('b'));rival=prob.transpose(0,2,1)
  both=edges(col('both'));choice=(prob-both).clip(0.)
  refuse=choice.transpose(0,2,1)
  neither=(exist-prob-rival+both).clip(0.)
  on=(refuse+.08)/(rival+.16)
  off=(neither+.08)/(1.-rival+.16)
  side=prob-rival
  extra=edges(col('da'),col('db'))
  numeric=edges(col('gap'),-col('gap'))
  if name=='binary':extra.fill(0.);numeric.fill(0.)
  if spec in ('prior','programme'):rev=np.zeros_like(prob)
  else:rev=edges(col('reversal'),-col('reversal'))*np.sqrt(plain('reversible'))
  dose=prob+.22*extra
  gap=.8*side+.1*(extra-extra.transpose(0,2,1))+.2*numeric
  signed=.5*np.log((choice+.08)/(refuse+.08))
  potential=solve(gap)
  disagreement=potential[:,:,None]-potential[:,None,:]-gap
  strength0=exist*expit(12*(peak-.42))
  can=project(prob)
  summary=dict(signed=project(signed),p=can,opposing=project(rival),joint=project(both),left=project(choice),right=project(refuse),
       low=project(neither),loss_vs_active=project(on),loss_vs_weak=project(off),
       opponent=anchored(on),winner=anchored(prob),confidence=anchored(dose),first_gap=anchored(side),
       tension=project(np.abs(disagreement)),order=potential,difference=project(gap),numeric=project(numeric),
       effect=project(extra),reversal=project(rev),reversed_potential=solve(rev),
       network=solve(signed),joint_bias=project(both-rival*prob),local_dose=project(dose),
       spread=project((prob-can[:,:,None])**2),favours=(strength0*choice).max(2),against=(strength0*refuse).max(2),
       best=(strength0*prob).max(2),worst=(strength0*(1.-prob)).max(2),
       dominant=anchored(refuse),cap=(strength0*both).max(2),
       strong_first=anchored(on*peak),evidence=project(strength0*(prob-.5)))
  x=np.stack(list(summary.values()),axis=2).astype('f')
  assert np.isfinite(x).all()and (x[pair_count==0]==0).all()
  return x,list(summary)
 return np.stack(list(cols.values()),axis=2).astype('f'),list(cols),mode
def inspect(addr,ids,mask,modes):
 common,cols,head=pair_fields(addr,ids,mask)
 blocks={'support':common};names={'support':cols}
 for method in modes:
  if method not in ('native','support'):
   blocks[method],names[method]=head(method)
 return blocks,names
def table_matrix(g,q,ids,methods=VIEWS,chunk=256):
 blocks={};head=None
 for i in range(0,len(q),chunk):
  at=slice(i,i+chunk)
  score,m=addressed(g,q[at],ids[at])
  columns,keys=inspect(score,ids[at],m,methods)
  if head is None:
   head=keys
   blocks={name:np.empty((len(q),W,len(tags)),'f')for name,tags in keys.items()}
  assert keys==head
  for name,cols in columns.items():blocks[name][at]=cols
 return blocks,head
