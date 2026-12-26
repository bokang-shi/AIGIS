"""Query-conditioned evidence allocation without access to an evaluation roster.

The learned and hand-calibrated policies use donor grouping, protein evidence,
training-reference exposure and chemistry matching. The full scorer operates
on all 20,429 humans. A short-list approximation is used during search only.
"""
from receiver_scores import *
from calibrated18 import Reference
from slatefusion import training_labels,receiver_name
from collections import OrderedDict
LEVELS=('prot0','family1','offaxis','offaxis_c34_clean','offaxis_natural','offaxis_bdb')
def reference(model,fit):
 f=(A/'full/phase17/reference'/(fit+'.npz'))if LOCAL else I/'receiver'/('prior_'+fit+'.npz')
 return Reference(model,f)
def allocation_input(model,ref,e,knn):
 s=e['within'];t=e['template']
 # Component 0 is unlinked, 1 linked, 2 known. None of the features sees
 # which proteins are deliberately held out or carry any test annotations.
 groups=model.parts[1]
 slots=torch.stack([t[:,idx].topk(10,dim=1).values for idx in groups],dim=1)
 vmax=slots[:,:,0];spread=(vmax-slots[:,:,9]).clip(0,2.)
 gap=(vmax[:,1]-vmax[:,0]).clip(-1.,1.)
 gap2=(vmax[:,2]-torch.maximum(vmax[:,1],vmax[:,0])).clip(-1.,1.)
 near=model.tensor(knn['chemical'])[:,0];overlap=model.tensor(knn['profile'])[:,0]
 excess=e['excess'].clip(0,20)
 m=torch.stack([excess[:,idx].amax(1)for idx in groups],1)
 tm=torch.stack([e['transported'][:,idx].amax(1)for idx in groups],1)
 contrast=torch.tanh(tm[:,1]-tm[:,0])
 context=torch.stack([gap, gap2, spread[:,1]-spread[:,0], (near-.6)*2, (overlap-.7)*2, (m[:,1]-m[:,0]).tanh(),contrast],1)
 # Scores are never normalized on other test queries.
 tail=ref.tail_delta;freq=ref.freq
 residual=(e['response']+.5*e['transported']).clamp(-4,4)
 base=(s-ref.p95)/ref.scale
 return dict(slots=slots,features=context,score=s,condition=residual,observed=e['observed'],tail=tail,freq=freq,standard=base)
# Anchors and learned weights share one inference routine.
PARAMS=('unknown','linked','gap','seen','dispersion','analogue','profile','empirical','transport','unlinked_frequency','linked_frequency','tail','conditional','scale','mass')
BOUND=np.array([.44,.65,.69,.48,.60,.56,.48,.47,.52,1.05,1.05,.75,.46,.19,.54])
def anchor(**kw):
 assert set(kw)<=set(PARAMS)
 return np.array([kw.get(k,0.)for k in PARAMS],dtype='f')
anchors={'original':anchor(),'linked':anchor(linked=.30),'popular':anchor(linked_frequency=.55,unlinked_frequency=.55),
         'anti_hub':anchor(linked_frequency=-.55,unlinked_frequency=-.55),
         'combined':anchor(linked=.30,linked_frequency=.36,unlinked_frequency=.55),
         'family':anchor(linked=-.25,unlinked_frequency=.45),'evidence':anchor(linked=.04,gap=.4,dispersion=.35,empirical=.15,transport=.18)}
def shift(p,x):
 ctx=p['features']
 link=x[1]+x[2]*ctx[:,0]+x[4]*ctx[:,2]+x[5]*ctx[:,3]+x[6]*ctx[:,4]+x[7]*ctx[:,5]+x[8]*ctx[:,6]
 joint=x[0]+x[3]*ctx[:,1]
 return torch.stack([joint,(joint+link),torch.zeros_like(link)],dim=1).clamp(-1.2,1.2)
def group_value(p,x,j):
 v=p['score']
 if j==2:return v
 return v+x[9+j]*p['freq']+x[11]*p['tail']+x[12]*p['condition']+x[13]*p['standard']+x[14]*p['observed']
@torch.inference_mode()
def adjusted(model,e,inp,x):
 x=model.tensor(x)
 prior=e['template']+shift(inp,x)[:,model.g]
 w=e['within'].clone()
 for j,loc in enumerate(model.parts[1][:2]):
  v={k:g[...,loc]for k,g in inp.items()if k not in ('features','slots')}
  w[:,loc]=group_value(v,x,j)
 return prior,w
@torch.inference_mode()
def compress(model,inp,keep=96):
 # Short lists cover the extrema of reference adjustments. Never insert
 # measured test labels, desired IDs, or a guaranteed test positive.
 table={k:inp[k]for k in ('features','slots')};groups=model.parts[1]
 blocks={k:[]for k in ['ids','score','condition','standard','observed','freq','tail']}
 for j,loc in enumerate(groups):
  s=inp['score'][:,loc]
  selection=torch.full_like(s,-1e4)
  def nominate(a,n):
   v,index=a.topk(n,1)
   merit=1.-torch.arange(n,device=s.device)[None,:]/n
   selection.scatter_reduce_(1,index,merit.expand_as(v),'amax',include_self=True)
  nominate(s,keep)
  if j!=2:
   select=[s+.95*inp['freq'][loc],s-.95*inp['freq'][loc],
           s+.60*inp['tail'][loc],s-.60*inp['tail'][loc],s+.35*inp['condition'][:,loc],
           s-.35*inp['condition'][:,loc],s+.35*inp['observed'][:,loc],
           s+.15*inp['standard'][:,loc]]
   for raw in select:nominate(raw,26)
  selection.scatter_(1,s.topk(16,1).indices,3.)
  ids=loc[selection.topk(keep,1).indices]
  blocks['ids'].append(ids)
  for k in blocks:
   if k=='ids':continue
   a=inp[k];y=a[ids]if a.ndim==1 else a.gather(1,ids)
   blocks[k].append(y)
 for k,b in blocks.items():
  y=torch.stack(b,dim=1)
  table[k]=y if k=='score'else (y.int() if k=='ids'else y.half())
 return table
@torch.inference_mode()
def shortlist(p,x):
 # Scores of other targets can affect which template slots are won, but no
 # outcome, accession, or known test coverage enters this method.
 values=p['slots']+shift(p,x)[:,:,None]
 col=values.flatten(1).topk(10,1).indices
 parts=[]
 for k in range(3):
  a=group_value({name:v[:,k]for name,v in p.items()if name in ('score','freq','tail','standard','observed','condition')},x,k)
  ix=a.topk(10,1).indices;parts.append(p['ids'][:,k].gather(1,ix))
 return torch.cat(parts,1).gather(1,col)
def prepare(name,pilot=False):
 fit=receiver_name(name);model=get_receiver(fit);ref=reference(model,fit);p=panel(name)
 check=check_permitted(p,model,fit);x=raw_queries(p);dest=SCR/'allocation'/name
 manifest=dict(fit=fit,reference=ref.sha,source=groupcheck(p),training=check,code=sha(Path(__file__)))
 paths=[];matches={k:0 for k in anchors};total=0
 for lo in range(0,len(x),2048):
  path=dest/f'part{lo:06d}.npz';side=path.with_suffix('.json')
  if not pilot and path.exists()and side.exists():
   z=load(side)
   if z['identity']==manifest and z['sha']==sha(path):paths.append(z);continue
  values=[];s=time.time()
  for i in range(lo,min(len(x),lo+2048),64):
   slab=x[i:i+64];e,knn=channels(model,slab);a=allocation_input(model,ref,e,knn);z=compress(model,a)
   if i==lo:
    for k,w in anchors.items():
     act=shortlist(z,model.tensor(w));template,within=adjusted(model,e,a,w)
     order=model.ranked(dict(template=template,within=within),10)[0]
     matches[k]+=int((act==order).sum())
    total+=order.numel()
    if pilot:
     stamp(name,'matches',matches,total);assert matches['original']>=total*.997;return
   values.append({k:u.cpu().numpy()for k,u in z.items()})
  save(path,**{k:np.concatenate([v[k]for v in values])for k in values[0]})
  meta=dict(name=path.name,sha=sha(path),identity=manifest,first=lo)
  write(side,meta);paths.append(meta);stamp(name,lo,round(time.time()-s,2))
 if total:assert matches['original']>total*.995
 summaryfile=F/'allocation'/(name+'_cache.json')
 write(summaryfile,dict(identity=manifest,files=paths,matches=matches,positions=total,reference=ref.sha))
 done('allocation_cache_'+name,[summaryfile],source=groupcheck(p),prep=check)
def rows(name):
 p=panel(name);x=load(F/'allocation'/(name+'_cache.json'));assert x['identity']['source']==groupcheck(p)
 chunks=[]
 for file in x['files']:
  path=SCR/'allocation'/name/file['name'];assert sha(path)==file['sha']
  chunks.append(read(path))
 out={k:np.concatenate([v[k]for v in chunks])for k in chunks[0]}
 assert len(out['ids'])==len(p['ix'])
 return p,out
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--pilot',action='store_true');a.add_argument('--panel')
 args=a.parse_args();torch.set_num_threads(TH);torch.set_float32_matmul_precision('highest')
 prepare(args.panel or LEVELS[SLOT-1],args.pilot)
