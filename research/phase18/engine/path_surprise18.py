"""Training-only response references for proteome-wide Independent Prediction.

Reference distribution consists of study-excluded, protein-excluded retrievals
of nested training ligands. It is NOT an assay-null probability distribution.
The unsupervised normalization has no access to other evaluation molecules.
"""
from alignment_paths18 import *
from pred18 import metrics

VARIANTS=('all_sites','site_role','complete','all_random','all_sequence','all_order')
def lookup(tag,fit,dev):
 if tag=='complete':
  return 'p_complete_wide_91783',lambda:LinkSpace(dev)
 if tag=='site_role':
  return 'chemistry_site_role_wide_91783',lambda:SiteSpace(dev,'site_role')
 if tag.startswith('all_')and tag in ALG:
  return 'aligned_'+tag+'_wide_91783',lambda:AlignSpace(fit,tag,dev)
 raise ValueError(tag)

def get_reference(fit,p,meta,n=1536):
 a=design(p);rng=np.random.default_rng(729051)
 idx=[];feat=[];doc=[];ids=[];group=[];arms=[]
 for kind in ('sequence','family'):
  for ep in episodes(p,kind,a):
   i=len(arms);h=meta['train'][i]
   assert h['kind']==kind and h['fold']==ep['fold']
   assert sha(cache_path(fit,kind,ep['fold']))==h['hash']
   z=get_votes(p,fit,a,ep)
   ok=np.flatnonzero(((ep['qsrc'].astype('i8')+13)*1850021+725689)%31!=0)
   assert len(ok)==h['train_queries']
   # Equal episode representation. Avoid over-representing large series within
   # an arm while allowing more than one ligand from a large document.
   papers=ep['qsrc'][ok];counts=np.bincount(papers)
   weights=1./np.sqrt(counts[papers])
   select=rng.choice(ok,size=min(n,len(ok)),p=weights/weights.sum(),replace=False)
   x=ep['donors'][z['index'][select]]
   assert np.all(z['features'][select,0,0]>0)and not np.isin(x,ep['rec']).any()
   idx.append(x);feat.append(z['features'][select]);doc.append(ep['qsrc'][select])
   ids.append(ep['query'][select]);group.append(np.full(len(x),i,'i2'))
   arms.append(dict(kind=kind,fold=ep['fold'],rows=len(select),papers=len(np.unique(doc[-1]))))
 return dict(index=np.concatenate(idx),features=np.concatenate(feat),paper=np.concatenate(doc),
             arm=np.concatenate(group),ligand=np.concatenate(ids),selection=json.dumps(arms))

def load_chem(p,fit,d):
 k=O/'admission'/('chem_'+p['name']+'.npz')
 if not k.is_file():return external(p)
 v=verified('chemistry_'+p['name']);assert v['event_veto']==sha(I/'evaluation/publication_guard18.npz')
 c=read(k)
 assert str(c['source'])==groupcheck(p) and str(c['fit'])==identity(p)
 assert str(c['bank'])==fit and c['keys'].tolist()==FEATURES
 ix=np.searchsorted(d,c['ids']);assert np.array_equal(d[ix],c['ids'])
 return ix,c['features']

@torch.inference_mode()
def moments(net,kernel,z,dev):
 n=len(z['index']);k=kernel.shape[-1]
 # Retain all three channels of each empirical reference in memory only.
 buf=torch.empty((3,n,k),device=dev,dtype=torch.float16)
 for i,score in scoring(net,z['index'],z['features'],kernel,dev,cap=96):
  buf[:,i:i+score.shape[1]]=score.half()
  if i%3072==0:stamp('reference',i,n)
 out=[]
 for j in range(0,k,256):
  y=buf[:,:,j:j+256].float()
  m=.52*y[0]+y[1]+.34*y[2]
  y=torch.cat([m[None],y])
  mu=y.mean(1);sd=y.std(1,unbiased=False)
  ix=[round(b*(n-1))for b in (.10,.01,.001)]
  largest=torch.topk(y,ix[0]+1,dim=1,sorted=True).values
  out.append(torch.stack([mu,sd,*[largest[:,i]for i in ix],largest[:,0]]).cpu())
 a=torch.cat(out,2)
 assert torch.isfinite(a).all()and torch.all(a[3:]>=a[2:-1])
 return a

def transformations(raw,refs,known):
 mu,sd,q90,q99,q999,hi=refs
 exposure,active,sign=raw
 mix=.52*exposure+active+.34*sign
 y=torch.cat([mix[None],raw])
 # Regularize low-variance recipients, including those with missing evidence.
 floor=.24*sd.median(1,keepdim=True).values.clamp_min(.25)
 z=(y-mu[:,None])/(sd+floor)[:,None]
 wide=(y-q90[:,None])/((q99-q90).clamp_min(0)+.6*sd+floor)[:,None]
 tail=(y-q99[:,None])/((q999-q99).clamp_min(0)+.7*sd+floor)[:,None]
 rare=.45*z[0]+.82*wide[0]+.56*tail[0]
 signed=.6*z[2]+.5*wide[2]+.33*tail[2]+.42*z[3]+.32*wide[3]
 score=.64*rare+.36*signed
 def relative(v):
  # Compare candidates within each individual query only.
  c=v-v.mean(1,keepdim=True)
  return c/(c.square().mean(1,keepdim=True).sqrt().clamp_min(.05))
 calibrated=relative(score)
 common=relative(mix)
 blend=.43*common+.57*calibrated
 return dict(mix=mix,zscore=z[0],tail=tail[0],evidence=rare,signed=signed,balanced=blend,
             residual=.22*common+.78*calibrated,anchored=.73*common+.27*calibrated,
             unsupported=blend.masked_fill(known[None],-1e4))

def benchmark(tag,split,cols,cfg,p,known,net,kernel,refs,dev,fit,d):
 idx,feat=load_chem(p,fit,d)
 cs={};out=[];rows=[];base=read(O/'paths'/p['name']/(tag+'_mixed.npz'),'top','top_scores','source_sha')
 assert str(base['source_sha'])==groupcheck(p)
 for i,raw in scoring(net,idx,feat,kernel,dev,cap=96):
  for k,y in transformations(raw,refs,known).items():
   if k not in cs:cs[k]=Collector(p,split+'_'+k)
   cs[k].add(i,y)
 b=cs['mix'];delta=np.abs(b.raw-base['top_scores'])
 replay=dict(panel=p['name'],positions=int(b.top[:,:10].size),matched=int((b.top[:,:10]==base['top'][:,:10]).sum()),
             set_top10=int((np.sort(b.top[:,:10],1)==np.sort(base['top'][:,:10],1)).all(1).sum()),max_abs=float(delta.max()))
 stamp('replay',replay)
 if replay['matched']<.993*replay['positions'] or replay['max_abs']>.025:raise RuntimeError(replay)
 assert not known[torch.as_tensor(cs['unsupported'].top,dtype=torch.long,device=dev)].any()
 for c in cs.values():
  path,stat=c.finish(O/'reference'/p['name'],details=True)
  out.append(path);rows.append(stat)
 return out,rows,replay

@torch.inference_mode()
def run_reference(key,fit,n=1536,device='cuda'):
 assert SCOPE=='publication'
 start=time.time();ps=selected(fit);p=ps[0]
 tag,make=lookup(key,fit,device)
 cutoff=tag+'_'+fit;name='ref_'+key+'_'+str(n)+'_'+fit
 if (J/(name+'.json')).exists():verified(name);return
 source=verified(cutoff);path=M/'paths'/cutoff/'model.pt';assert source['model_sha']==sha(path)
 data=torch.load(path,map_location='cpu',weights_only=True);meta=json.loads(data['meta'])
 d=np.array(meta['donors']);assert np.array_equal(np.unique(p['target']),d)
 assert meta['source']==identity(p)and meta['registry']==str(axis()['axis_sha256'])
 set_seed(data['cfg']['seed']);net=recover(data,device,meta)
 stamp(name,'loading reference')
 z=get_reference(fit,p,meta,n)
 stamp(name,'loading recipient information')
 space=make()
 assert space.identity==meta['biological']
 space.block(d[:3],d[:7]);cols=chosen_features(space.names,data['cfg']['view'])
 assert [space.names[i]for i in cols]==meta['channels']
 K=kernel_tensor(net,space,d,cols,device);del space
 r=moments(net,K,z,device)
 out=M/'reference'/name/'norms.npz'
 save(out,values=r.numpy(),parameters=['mean','sd','q90','q99','q999','max'],channels=['mixed','exposure','active','sign'],
      **{k:v for k,v in z.items()if k not in ('index','features')},fitted=sha(path),axis=meta['registry'])
 known=torch.zeros(p['n'],dtype=torch.bool,device=device);known[d]=True
 files=[out];rows=[];replay=[]
 for x in ps:
  assert identity(x)==identity(p)
  paths,stats,test=benchmark(tag,name,cols,data['cfg'],x,known,net,K,r.to(device),device,fit,d)
  files+=paths;rows+=stats;replay.append(test)
 f=F/'reference'/(name+'.tsv');table(f,rows);files.append(f)
 done(name,files,bank=fit,model=cutoff,model_sha=sha(path),selection=json.loads(z['selection']),
      source=meta['source'],axis=meta['registry'],replay=replay,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated())
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--tag',choices=VARIANTS);ap.add_argument('--fit',choices=NAMES,default='common')
 ap.add_argument('--n',type=int,default=1536);opts=ap.parse_args()
 torch.set_num_threads(TH);torch.set_float32_matmul_precision('highest')
 run_reference(opts.tag or VARIANTS[SLOT-1],opts.fit,opts.n)
