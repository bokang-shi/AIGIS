"""Resumable historical training. No post-2023 evaluation opens during fitting."""
from cross_inputs18 import assays,reference,protein,unpackbits,sample,ROOT,FPIN
from cross_network18 import PairModel,calc
from paths18 import *
import torch,argparse,gc,math,copy,shutil
def provenance():
 return {k:sha(Path(__file__).with_name(k+'.py'))for k in ('cross_network18','cross_inputs18','cross_train18','role_history18','series_common18')}
def save_tensor(f,z):
 t=tmp(f);torch.save(z,t);t.replace(f)
def load_tensor(p):
 return torch.load(p,map_location='cpu',weights_only=True)
def fit(tag,view,seed,x,bits,bio,known,digests,dev,*,epochs=18,size=1152,width=128,test=False):
 name='cross_assay_'+tag;path=ROOT/tag
 if (J/(name+'.json')).exists():verified(name);return
 t=time.time()
 if shutil.disk_usage(M).free<7*2**30:raise RuntimeError('Preserve local headroom')
 h,lists,info=assays(dev,seed,view=='shuffle')
 actual='full'if view=='shuffle'else view
 rec=tuple(z[known]for z in bio[:2])+(bio[2],);idx=torch.arange(len(known),device=dev)
 model=PairModel(len(known),d=width,view=actual).to(dev)
 # Unchanged treatment frequency in controls, and modest support weighting.
 freq=h['support'];weight=((400./freq.clamp_min(10)).pow(.21)).clamp(.63,2.7)
 weight=weight/weight[h['t']].mean()
 reg=provenance();records=[];files=[]
 spec=dict(tag=tag,view=view,seed=seed,epochs=epochs,batch=size,hidden=width,distribution=info,inputs=digests,
  source=reg,reference=FPIN,interval_epochs=[a for a in (2,5,10,18,30)if a<=epochs])
 if epochs not in spec['interval_epochs']:spec['interval_epochs'].append(epochs)
 folder=path/'resume.pt';checkpoint=None
 opt=torch.optim.AdamW(model.parameters(),lr=1.1e-3,betas=(.9,.97),weight_decay=.023,fused=True)
 if folder.is_file()and not test:
  checkpoint=load_tensor(folder);assert spec==checkpoint['spec']
  records=checkpoint['log'];model.load_state_dict(checkpoint['model']);opt.load_state_dict(checkpoint['opt'])
  files.extend(path/f'epoch{j}.pt'for j in spec['interval_epochs']if j<=len(records))
  del checkpoint
 stamp(tag,'begin',info,'offset',len(records))
 steps=math.ceil(len(h['q'])/size)
 for epoch in range(len(records)+1,epochs+1):
  torch.manual_seed(seed+epoch*4891);tic=time.time()
  perm=torch.randperm(len(h['q']),device=dev)
  report=[];model.train()
  for j,rows in enumerate(perm.split(size)):
   if test and j>=12:break
   progress=(epoch-1+j/steps)/epochs
   lr=.00135*min(1.,.10+8.*(epoch-1+j/steps))* (.095+.905*(.5+.5*math.cos(math.pi*progress)))
   for group in opt.param_groups:group['lr']=lr
   a,b=sample(lists[0],size//5);c,d=sample(lists[1 if j%3 else 2],size//5)
   n=len(rows)
   r=torch.cat((rows,a,b,c,d));q=h['q'][r]
   batch=(n,len(a),len(c),x[q],unpackbits(bits[q]),h['t'][r],h['y'][r],h['px'][r])
   opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
    loss,metrics=calc(model,batch,rec,idx,h,actual,weight)
   loss.backward()
   torch.nn.utils.clip_grad_norm_(model.parameters(),1.75)
   opt.step();report.append(metrics)
   if epoch==1 and j==6:stamp(tag,'first',np.round(torch.stack(report).mean(0).cpu().numpy(),4),round(time.time()-tic,2))
  scores=torch.stack(report).mean(0).cpu().numpy()
  if not np.isfinite(scores).all():raise FloatingPointError('Invalid objective')
  stamp(tag,epoch,round(float(scores[0]),5),round(float(scores[2]),5),round(float(scores[-1]),4),round(time.time()-tic,2))
  records.append(dict(epoch=epoch,rate=lr,seconds=time.time()-tic,**dict(zip(['total','retrieve','classify','quantity','cell','siblings','accuracy','lead'],map(float,scores)))))
  if test:return
  if epoch in spec['interval_epochs']:
   f=path/f'epoch{epoch}.pt'
   save_tensor(f,dict(spec=spec,model=model.state_dict(),epoch=epoch))
   v=load_tensor(f)
   assert all(torch.equal(v['model'][k],a.detach().cpu())for k,a in model.state_dict().items())
   del v;files.append(f)
  save_tensor(folder,dict(spec=spec,log=records,model=model.state_dict(),opt=opt.state_dict()))
  table(F/'cross_assay'/(tag+'.tsv'),records)
 files.append(F/'cross_assay'/(tag+'.tsv'));files.append(folder)
 done(name,files,spec=spec,seconds=time.time()-t)
def run(opts):
 assert LOCAL and SCOPE=='publication'
 dev='cuda'
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.62)
 torch.backends.cuda.matmul.allow_tf32=True
 torch.backends.cudnn.allow_tf32=True
 b,i,v=protein(dev);x,bits=reference(dev)
 stamp('inputs verified',len(i),len(x),round(torch.cuda.max_memory_allocated()/2**30,2))
 for k in opts.views:
  torch.manual_seed(opts.seed);np.random.seed(opts.seed)
  tag=k+'_'+str(opts.seed)
  fit(tag,k,opts.seed,x,bits,b,i,v,dev,epochs=opts.epochs,size=opts.batch,width=opts.width,test=opts.test)
  gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('views',nargs='+',choices=['full','assay','identity','hybrid','sequence','pocket','latent','print','quantitative','nominate','shuffle','unpaired'])
 parser.add_argument('--seed',type=int,default=88391);parser.add_argument('--epochs',type=int,default=18)
 parser.add_argument('--batch',type=int,default=1152);parser.add_argument('--width',type=int,default=128)
 parser.add_argument('--test',action='store_true')
 run(parser.parse_args())
