"""Joint Prediction from chemical neighbourhoods and receptor evidence.

No outcome or target assignment fields, patent groups, benchmark labels or
panel-specific constraints are used to build the library. Every prediction
is conditional on its library, and an independent score is always preserved.
"""
import numpy as np,torch,sys,os,time,math,gc,collections
from pathlib import Path
from context_search18 import unpack
from role_spatial18 import reference,region,hist,gather_queries,templates
import paths18 as store
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from role_aggregate18 import training_roster
N=20429
PANELS=('offaxis','supported_late')
def library():
 reg=training_roster();one=[];origin=[];phys=[];five=[];ids=[];mol=[]
 for arm,name in enumerate(PANELS):
  ix,fp,p=gather_queries(name,reg)
  q=hist.registered(name)
  assert np.array_equal(fp,q['five'])
  origin.append(ix);one.append(np.full(len(ix),arm,'i1'))
  five.append(fp[ix]);phys.append(p[ix]);ids.append(np.c_[q['neutral'][ix],q['conn'][ix]])
  m=hist.signed_array(store.I/'evaluation'/(name+'_features.npz'),hist.LATEVEC[name],['molecule','panel_sha256'])
  assert str(m['panel_sha256'])==hist.PANELS_LATE[name][0]
  mol.append(m['molecule'][ix])
 q=dict(origin=np.concatenate(origin),panel=np.concatenate(one),ids=np.concatenate(ids),
        five=np.concatenate(five),phys=np.concatenate(phys),mol=np.concatenate(mol))
 return q
def components(q):
 fp=q['five'];n=len(fp)
 key=np.ascontiguousarray(fp[:,0]).view('V256').ravel()
 _,ix=np.unique(key,return_inverse=True)
 _,ic=np.unique(q['ids'].ravel(),return_inverse=True)
 grp=np.c_[ic.reshape(n,2),ix.ravel()+int(ic.max())+1]
 ncols=int(grp.max())+1
 g=csr_matrix((np.ones(n*3,dtype='i1'),(np.repeat(np.arange(n),3),n+grp.ravel())),shape=(n+ncols,n+ncols))
 _,labels=connected_components(g,directed=False)
 _,arr=np.unique(labels[:n],return_inverse=True);arr=arr.ravel()
 # Canonical representative is ordered by its packed chemical views.
 # A repeated chemical cannot supply evidence to itself.
 bytekey=fp.reshape(n,-1).view('V1280').ravel()
 rank=np.unique(bytekey,return_inverse=True)[1].ravel()
 order=np.lexsort((rank,arr));rep=order[np.r_[True,np.diff(arr[order])>0]]
 assert np.array_equal(arr[rep],np.arange(len(rep))) and len(np.unique(key[rep]))==len(rep)
 return rep,arr
def graph(q,seed=73121):
 rep,group=components(q)
 n=len(rep);device='cuda';k=40
 assert n>k
 fp=q['five'][rep]
 ref,pop=unpack(torch.as_tensor(fp,device=device))
 plans=collections.defaultdict(list)
 for i in range(0,n,192):
  sl=slice(i,i+192)
  for j in range(5):
   common=(ref[j,sl]@ref[j].T).float()
   value=common/(pop[j,sl,None]+pop[j,None,:]-common).clamp_min_(1)
   if j==0:b=value*.36
   else:b.add_(value,alpha=.16)
  pos=torch.arange(len(b),device=device)
  b[pos,pos+i]=-9.
  score,ids=b.topk(k,dim=1)
  plans['index'].append(ids.cpu().numpy())
  plans['similarity'].append(score.cpu().numpy())
 links=np.vstack(plans['index']);sim=np.vstack(plans['similarity'])
 assert np.all(links!=np.arange(n)[:,None]) and np.all(np.diff(sim,axis=1)<=0)
 # One global derangement of the graph, with the same per-query weights.
 # Roll neighbours through a cyclic random order so no redrawn
 # neighbour is itself or the same molecule twice.
 r=np.random.default_rng(seed);seq=r.permutation(n);null=np.empty_like(links)
 null[seq]=seq[(np.arange(n)[:,None]+np.arange(1,k+1)[None,:])%n]
 assert np.all(null!=np.arange(n)[:,None])
 return dict(representative=rep,group=group,index=links,similarity=sim,scrambled=null)
def graph_stats(t):
 return {k:float(x)for k,x in zip(['p10','median','p90'],np.percentile(t['similarity'][:,0],[10,50,90]))}
def pool(m,peers,weight,chunk=12):
 # Fixed succession of small reductions, keeping the complete axis until ranking.
 out=m.new_zeros((len(peers),m.shape[1]),dtype=torch.float32)
 for i in range(0,peers.shape[1],chunk):
  col=peers[:,i:i+chunk]
  val=m.index_select(0,col.flatten()).reshape(len(peers),col.shape[1],m.shape[1]).float()
  out.add_(torch.bmm(weight[:,None,i:i+chunk],val).squeeze(1))
 return out
def surface(x,data,kind):
 if kind!='template':
  return region.spatial(x,data)[kind]
 raise ValueError(kind)
def stats(kind):
 if kind=='template':return None
 h=store.M/'spatial/conditional.npz'
 z=store.read(h,kind+'_mu',kind+'_sd',kind+'_tail',kind+'_extreme')
 return tuple(torch.as_tensor(z[kind+'_'+n],device='cuda')for n in ('mu','sd','tail','extreme'))
def evaluate(name,q,graph,banks):
 model,tpl,meta=banks
 observed=torch.as_tensor(hist.active_bank(),device='cuda')
 # The tagged-receptor mass prior is fixed and not inferred from this library.
 prior=meta[2]
 rep=graph['representative'];groups=graph['group']
 n=len(groups);tick=time.time()
 f=store.O/'joint_structure'/('raw_'+name+'.npz')
 tag='joint_structure_'+name
 if (store.J/(tag+'.json')).is_file():store.verified(tag);return
 matrix=torch.empty((n,N),dtype=torch.float16,device='cuda')
 for j in range(0,n,4096):
  ss=slice(j,j+4096)
  x=region.a.pack_chem(q['five'][ss],q['phys'][ss],'cuda')if name!='template'else None
  for i in range(j,min(j+4096,n),96):
   sl=slice(i,min(i+96,j+4096))
   y=surface(x[i-j:i-j+96],model,name) if name!='template' else templates(q['five'][sl],tpl)[0]
   matrix[sl]=y.half()
  if j%16384==0:store.stamp(name,'individual',j,round(time.time()-tick,1))
 mem=matrix[torch.as_tensor(rep,device='cuda')]
 mu=mem.mean(0,dtype=torch.float32)
 # Distinct library-relative and frozen training-background controls.
 bg=stats(name)
 if bg is not None:u,s,tail,extreme=bg
 output=collections.defaultdict(list)
 for j in range(0,n,64):
  r=slice(j,j+64);g=groups[r]
  ids,sim,null=[torch.as_tensor(graph[k][g],device='cuda')for k in ['index','similarity','scrambled']]
  rank=torch.arange(sim.shape[1],device='cuda')
  width=sim[:,0:1]
  weight=torch.softmax(11.*sim-.23*torch.log1p(rank.float()),1)
  mean=pool(mem,ids,weight)
  random=pool(mem,null,weight)
  independent=matrix[r].float()
  # Weak neighbours contribute little. The cap prevents a singleton
  # observation from being erased by a dense chemical series.
  trust=((width-.30)/.38).clip(0.,1.)
  def record(key,score):
   assert torch.isfinite(score).all()
   whole=region.a.rank(score,10)
   # Fixed-size storage across all groups, including the last mixed block.
   k=24
   hidden=region.a.rank(score.masked_fill(observed[None,:],-1.e4),k)
   output[key+'_all'].append(whole.cpu().numpy());output[key+'_u'].append(hidden.cpu().numpy())
   output[key+'_evidence'].append(score.gather(1,hidden[:,:4].long()).cpu().numpy().astype('f2'))
  shift=0 if name=='template'else prior
  record('independent',independent+shift)
  record('kernel',independent*(1.-.72*trust)+mean*(.72*trust)+shift)
  record('null',independent*(1.-.72*trust)+random*(.72*trust)+shift)
  record('contrast',independent+.95*(mean-mu)*trust+shift)
  record('series',independent+.75*(mean-random)*trust+shift)
  if bg is not None:
   record('enriched',independent+.97*(mean-u)/s.clamp_min(.65)*trust+shift)
   record('tail',independent+.8*((mean-tail)/(extreme-tail).clamp_min(.38)).clip(-5.,5.)*trust+shift)
  if j%16384==0:store.stamp(name,'joint',j,round(time.time()-tick,1))
 del mem,matrix
 store.save(f,**{k:np.concatenate(v)for k,v in output.items()},origin=q['origin'],panel=q['panel'])
 store.done(tag,[f],library=store.sha(store.O/'joint_structure/combined.npz'),source=PANELS,instance=name,seconds=time.time()-tick,
      estimated_queries=n,unique=len(rep),method='top40 mean five-view peers, matched weight null, common library',code=store.sha(Path(__file__)))
def run(arms):
 assert store.LOCAL and store.SCOPE=='publication'
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.53)
 q=library();f=store.O/'joint_structure/combined.npz'
 if (store.J/'joint_structure_lib.json').exists():store.verified('joint_structure_lib');g=store.read(f)
 else:
  g=graph(q);store.save(f,**g,origin=q['origin'],panel=q['panel'])
  store.done('joint_structure_lib',[f],summaries=graph_stats(g),query=len(q['origin']),unique=len(g['representative']),
    seed=73121,script=store.sha(Path(__file__)),pins=hist.PANELS_LATE)
 assert np.max(np.abs(g['group'][g['representative']]-np.arange(len(g['representative']))))==0
 store.stamp('graph',len(g['group']),len(g['representative']),graph_stats(g))
 gc.collect();torch.cuda.empty_cache()
 banks=reference()
 for kind in arms:evaluate(kind,q,g,banks);gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 with torch.inference_mode():run(sys.argv[1:] or ['site','max_site','template'])

