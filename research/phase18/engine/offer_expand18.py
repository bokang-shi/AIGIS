"""Retrieve exact dose and analogue evidence for chemically distant offers.

Candidate lists are frozen before this pass. This only looks up the extra
48 targets, excluding each historical query's paper, aliases and scaffold.
"""
from field_extract18 import *
from offer_join18 import title,PRIMARY,DEPTH,TRIO
TAG='_'.join(TRIO)
def output(name,fold):
 key='offer_extended_'+name+'_'+str(fold)
 out=O/'offer/field'/(name+'_'+str(fold)+'.npz')
 return key,out
@torch.inference_mode()
def run(name,fold,surface,index,omit,donor,batch,probe=False):
 key,path=output(name,fold)
 label,original=title(name,fold,TAG)
 done0=verified(label)
 if not probe and (J/(key+'.json')).exists():
  assert verified(key)['source']==sha(original);return
 z=read(original,'ids','origin','index')
 base=z['ids'][:,PRIMARY:];idx=z['origin']
 assert base.shape==(len(idx),DEPTH)and len(idx)==done0['items']
 raw=None if name=='training'else molecules(name)
 if raw is None:assert np.array_equal(idx,index['origin'][z['index']])
 else:assert np.array_equal(idx,np.arange(len(idx)))
 fields=[];t=time.time();p=0
 for k in range(0,len(idx),batch):
  sl=slice(k,k+batch);loc=idx[sl]
  if raw is None:
   ix=tensor(loc).long()
   args=(surface.x[:,ix],surface.pop[:,ix],surface.dense[ix]);block=omit(loc)
  else:args=surface.queries(raw['five'][loc],raw['molecule'][loc]);block=None
  targets,features=surface.search(*args,tensor(base[sl]),tensor_block(block))
  preds=targets[:,:DEPTH].cpu().numpy()
  assert np.array_equal(base[sl],preds)
  v=features[:,:DEPTH].cpu().numpy()
  if not k:
   check_counts(preds,v,donor,block,surface.n)
   assert(v[:,:,0]>0).all()
  fields.append(v);p+=len(v)
  if p%8192==0:stamp(key,p,round(time.time()-t,2))
  if probe and k>0:break
 if probe:stamp('sampled',key,p);return
 assert p==len(idx)
 if shutil.disk_usage(R).free<6*2**30:raise OSError('preserve development space')
 tmpfile=tmp(path)
 with tmpfile.open('wb')as f:
  np.savez_compressed(f,ids=base,origin=idx,index=z['index'],features=np.concatenate(fields),columns=np.array(COLS))
 tmpfile.replace(path)
 done(key,[path],count=p,source=sha(original),network=label,code=sha(Path(__file__)),knn=sha(Path(__file__).with_name('field_surface18.py')),
  index=REFERENCE,authority=BASIS23,guard=GUARD,elapsed=time.time()-t)
@torch.inference_mode()
def main():
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,nargs='+',default=[8,*range(8)])
 p.add_argument('--batch',type=int,default=128);p.add_argument('--probe',action='store_true')
 opt=p.parse_args()
 assert SCOPE=='publication'and LOCAL
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.74)
 args=compute_references()
 for fold in opt.folds:
  for name in (('offaxis','supported_late')if fold==8 else ('training',)):
   run(name,fold,*args,opt.batch,opt.probe);gc.collect()
if __name__=='__main__':main()
