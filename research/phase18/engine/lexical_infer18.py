"""Independent ranking over all 20,429 accessions using registered cutoffs."""
from lexical_fit18 import *
from torch.nn import functional as tf
def exposure(k,episodes):
 d=k if k in DAYS else LAST
 target=R/'remote' if LOCAL else R
 stamp0=target/'publication/journal'/('cite_prior_'+d+'.json')
 meta=load(stamp0)
 assert meta['period']==d and all(int(h[:4])+2<=int(d[:4])for h in meta['train'])
 f=target/'publication/models/citations'/d/'probability.npz'
 assert meta['files'][f.relative_to(target).as_posix()]==sha(f)
 record=read(f,'risk','rich','structured')
 live=episodes.mask.cpu().numpy();risk=record['risk']
 assert np.array_equal(risk,episodes.risk.cpu().numpy())
 early=foundation(d+'/early','target')
 count=np.bincount(early['target'],minlength=N)
 assert np.array_equal(count==0,risk)
 def center(x):
  v=x.astype('f').copy()
  v[~live&risk]=np.median(v[risk&live]);v-=np.max(v[risk])
  v[~risk]=np.log((.5+count[~risk])/(.5+count.max()))
  assert np.isfinite(v).all()
  return pack(v,torch.float32)
 return center(record['structured']),center(record['rich']),sha(stamp0)
def top_rows(a,axis,budget):
 # Binned ties use ascending axis index, including uncovered proteins.
 u=torch.round(a[:,axis].clamp(-90.,90.)*512.).int()
 key=32768*u-axis.int()[None,:]
 score,idx=torch.topk(key,budget,dim=1)
 return axis[idx].short()
def classify(model,d,params,prior,ix,inspect=False):
 # One fixed compute shape for replay of an individual compound.
 size=len(ix);assert 0<size<=192
 h=ix[torch.arange(192,device=ix.device)%size]
 info,s,t=params;u,b=info
 qm,off=model.molecule(d,u,h)
 pair,logit=model.logits((qm,off),info)
 pair=pair[:size];logit=logit[:size]
 if model.mode=='no_sign':logit=torch.zeros_like(logit)
 def canon(z):
  mean=z[:,d.mask].mean(1,keepdim=True)
  return (z-mean)*d.mask[None]
 # Receptor-independent query offsets cancel. Missing profiles retain
 # neutral affinity. No centering is across evaluation molecules.
 pair=canon(pair)
 prob=canon(tf.logsigmoid(logit))
 active=pair+prob
 structured,rich=prior[:2]
 output={'event':top_rows(pair,t,10),'signed':top_rows(active,t,10),
   'shared':top_rows(active+.88*structured,t,10),'attention':top_rows(pair+.88*rich,t,10),
   'priority':top_rows(active+.88*rich,t,184),'chemical':top_rows(pair+.88*prob,s,10),
   'common':top_rows(active+.55*structured,s,10),'selective':top_rows(.65*pair+1.5*prob+.35*structured,s,10)}
 output.update(molecule=qm[:size].half(),offset=off[:size].float())
 if inspect:
  for _,v in output.items():assert v.isfinite().all()
 return output
def result(k,mode,seed):return O/'lexicon'/k/(mode+'_'+str(seed)+'.npz')
def marker(k,mode,seed):return 'lexical_'+k+'_'+mode+'_'+str(seed)
def scoremodel(cut,k,model_id,seed,d,prior,probe=False):
 title=marker(k,model_id,seed)
 if (J/(title+'.json')).exists()and not probe:verified(title);return
 name=token(cut,model_id,seed)
 rr=verified(name);assert compatible(rr['package']) and k in rr['next']
 assert max(v['last']for v in rr['history'].values())<=(2021 if k in DAYS else 2023)
 start=time.time();m=restore(model_id,file_net(cut,model_id,seed))
 with torch.no_grad():
  assert np.array_equal(d.axis,np.arange(N))
  active=torch.where(d.risk)[0];est=torch.where(~d.risk)[0]
  latent=m.encode(d)
  p=(latent,est,active);count=len(d.origin)
  sample=torch.tensor([0,1,8,17,9,37,count-1,2,0,17],device='cuda')
  batch=classify(m,d,p,prior,sample,True)
  scalar=[classify(m,d,p,prior,i[None])for i in sample]
  for field,values in batch.items():
   other=torch.cat([a[field]for a in scalar])
   if values.is_floating_point():torch.testing.assert_close(values,other)
   else:assert torch.equal(values,other),field
  if probe:stamp('verified',title,count);return
  rows={};q=torch.arange(count,device='cuda')
  for i,g in enumerate(q.split(192)):
   o=classify(m,d,p,prior,g)
   for key,x in o.items():
    if not i:rows[key]=torch.empty((count,*x.shape[1:]),dtype=x.dtype,device='cuda')
    rows[key][i*192:i*192+len(g)]=x
  for field,v in rows.items():
   assert torch.equal(v[sample],batch[field]),field
   if not v.is_floating_point():
    assert torch.all(d.risk[v.long()]==(field not in ('chemical','common','selective')))
  stored={key:z.cpu().numpy()for key,z in rows.items()}
  stored.update(origin=d.origin,recipient=latent[0].half().cpu().numpy(),bias=latent[1].cpu().numpy(),
     scale=m.scales.clamp(1.,3.85).exp().cpu().numpy(),present=d.mask.cpu().numpy())
  f=result(k,model_id,seed)
  save(f,**stored)
  done(title,[f],cut=cut,model=model_id,panel=k,n=count,risk=len(active),seed=seed,parity=len(sample),accessions=len(d.axis),
    weights=sha(J/(name+'.json')),attention=prior[2],release_code=sha(Path(__file__)),seconds=time.time()-start)
def perform(cuts,modes,seeds,probe=False):
 assert SCOPE=='publication';environment();sequence=seq_source()
 for cut in cuts:
  for k in CUTS[cut][1]:
   d=episode(k,sequence,False);prior=exposure(k,d)
   for m in modes:
    for seed in seeds:
     scoremodel(cut,k,m,seed,d,prior,probe);gc.collect();torch.cuda.empty_cache()
   del d;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
 p.add_argument('--cut',nargs='+',choices=CUTS,default=list(CUTS))
 p.add_argument('--seeds',nargs='+',type=int,default=SEEDS[:1]);p.add_argument('--probe',action='store_true')
 a=p.parse_args()
 with threadpool_limits(TH):perform(a.cut,a.modes,a.seeds,a.probe)
