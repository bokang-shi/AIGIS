"""Batch the broad support search. Each shard can be checked and resumed separately."""
from field_surface18 import *
import argparse,shutil,math
EPOCHS={'training':213310,'offaxis':2951,'supported_late':45119}
def registered():
 f=PRIVATE/'publication/journal/metric_overlap.json'
 assert sha(f)==EARLY
 return {k.replace(chr(92),'/'):v for k,v in load(f)['files'].items()}
def compute_references():
 h=clean_history()
 u=signed_array(PRIVATE/'publication/results/episodes/donors/reference.npz',REFERENCE)
 assert np.array_equal(u['index'],h['index'])
 y=donor_table(h,active_bank(),len(h['index']))
 fp=signed_array(D/'prints.npy',FPRINT)[h['index']]
 dense=signed_array(D/'molecule.npy',PROJ)[h['index']]
 return Surface(fp,dense,y),u,exclusions(u),y
def plan(digest):
 return dict(features=sha(Path(__file__).with_name('field_surface18.py')),worker=sha(Path(__file__)),
  training=BASIS23,guard=GUARD,reference=REFERENCE,axis=str(axis()['axis_sha256']),intervals=INTERVALS,assay=ASSAY,prints=FPRINT,
  molecule=PROJ,source=EARLY,receipt=digest,sources=[sha(Path(__file__).with_name(k+'.py'))for k in ('metric_network18','role_chem18','episodes18','role_history18')])
def check_counts(ix,counts,donor,avoid,n):
 # Disjoint reference ligands and active/weak support on a model-independent
 # sample, checked against the sparse historical edge list on the CPU.
 i,j=avoid if avoid is not None else (np.array([],int),np.array([],int))
 keys=np.repeat(np.arange(n),np.diff(donor['offset']))
 target=donor['rec'][donor['j']]
 for row in [0,1,len(ix)-1]:
  allowed=~np.isin(keys,j[i==row])
  for k,v in enumerate((np.ones(len(keys)),donor['active'],1.-donor['active'])):
   exp=np.bincount(target[allowed],weights=v[allowed],minlength=20429)
   np.testing.assert_allclose(np.log1p(exp[ix[row]]),counts[row,:,k],rtol=.001,atol=.001)
def tensor_block(b):
 return tuple(tensor(v).long()for v in b)if b is not None else None
def run(name,surface,index,block,donor,batch,probe=False,first=0,limit=None):
 proof=registered()
 tic=time.time();n=0;completed=0;files=[];checked=0;totals=[]
 raw=None if name=='training'else molecules(name)
 parent='publication/results/metric/metric_overlap/'+name+'/'
 for part,(rel,h)in enumerate(sorted((q,t)for q,t in proof.items()if q.startswith(parent))):
  source=PRIVATE/rel
  z=signed_array(source,h,['origin','ids'])
  start=n;n+=len(z['origin'])
  assert source.stem=='m%06d'%start
  if name=='training':assert np.array_equal(z['origin'],index['origin'][start:n])
  else:assert np.array_equal(z['origin'],np.arange(start,n))
  if part<first or (limit is not None and part>=first+limit):continue
  meta=plan(h);tag='field_'+name+'_'+str(part)
  dst=O/'field'/name/(source.stem+'.npz');files.append(dst)
  if not probe and (J/(tag+'.json')).is_file():
   m=verified(tag);assert m['meta']==meta
   continue
  rows=z['origin'][:min(len(z['origin']),batch*5)if probe else None]
  prior=tensor(z['ids'][:len(rows)]).long()
  originals=match(prior)[0]
  candidates=[];features=[]
  for k in range(0,len(rows),batch):
   loc=rows[k:k+batch]
   def acquire(ids):
    if name=='training':
     ix=tensor(ids).long()
     return (surface.x[:,ix],surface.pop[:,ix],surface.dense[ix]),block(ids)
    return surface.queries(raw['five'][ids],raw['molecule'][ids]),None
   (x,p,d),omit=acquire(loc)
   old=originals[k:k+batch]
   ids,data=surface.search(x,p,d,old,tensor_block(omit))
   assert len(ids)==len(loc)and (ids.sort(1).values.diff(dim=1)>0).all()
   ids=ids.cpu().numpy();feats=data.cpu().numpy()
   candidates.append(ids);features.append(feats)
   if k==0 and completed==0:
    check_counts(ids,feats,donor,omit,surface.n)
    subset=np.array([len(loc)-1,1,0,0,4],int)
    args,suppress=acquire(loc[subset])
    check,v=surface.search(*args,old[tensor(subset)],tensor_block(suppress))
    same=np.sum(check.cpu().numpy()==ids[subset]);checked+=int(same)
    assert same==len(subset)*WIDTH,(name,'prediction order',same)
    err=np.abs(v.float().cpu().numpy()-feats[subset].astype('f')).max()
    assert err<=.016,(name,'repeat error',err)
    stamp('replay',name,same,'feature tolerance',float(err))
  output=np.vstack(candidates);a=np.concatenate(features)
  if not probe:
   if LOCAL and shutil.disk_usage(R).free<6*2**30:raise RuntimeError('Preserve local development space')
   # Encode no post-2023 response in the candidate objects.
   tmpfile=tmp(dst)
   with tmpfile.open('wb')as handle:np.savez_compressed(handle,ids=output,features=a,origin=rows,columns=np.array(COLS),source=h)
   tmpfile.replace(dst)
   done(tag,[dst],meta=meta,items=len(rows),sample_checks=checked)
  completed+=1;totals.append(len(rows))
  stamp(name,part,sum(totals),'queries',round(time.time()-tic,2),'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
  if probe:break
 if not probe:assert n==EPOCHS[name]
 return files
@torch.inference_mode()
def main():
 p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true')
 p.add_argument('--batch',type=int,default=128)
 p.add_argument('--first',type=int,default=0);p.add_argument('--limit',type=int)
 p.add_argument('--panel',nargs='+',choices=list(EPOCHS),default=['offaxis','supported_late','training'])
 opt=p.parse_args();assert SCOPE=='publication'
 torch.set_num_threads(TH);torch.backends.cuda.matmul.allow_tf32=False
 if LOCAL:torch.cuda.set_per_process_memory_fraction(.805)
 t=time.time();args=compute_references()
 stamp('HP reference prepared',len(args[-1]['j']),round(time.time()-t,1))
 for name in opt.panel:
  result=run(name,*args,opt.batch,opt.probe,opt.first,opt.limit)
  stamp(name,len(result),round(time.time()-t,1));gc.collect()
if __name__=='__main__':main()
