"""Rebuild the 112-candidate predictions from signed chemical features.
A second end-to-end check supplies the molecular encoders and raw parent string.
"""
from paths18 import *
import torch,argparse
from types import SimpleNamespace
if LOCAL:sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
from offer_service18 import Ranking,CARD,transform,PIN,checked
from field_assess18 import reference
from metric_light18 import LATE
from offer_assess18 import original
def load_base(device):
 p=M/'metric'
 v=load(checked(p/'reference.json',PIN))
 f=checked(M/'episodes/assay.npz',v['assay']);b=read(f)
 w=read(checked(p/'common_isotropic/whitening_4.npz',v['transform']),'mean','transform')
 known=np.zeros(20429,bool);known[b['rec']]=True
 metric=SimpleNamespace(model=b,meta=dict(model=PIN))
 chem=SimpleNamespace(fp=np.load(checked(M/'seats_material/reference.npy',v['fingerprint']),mmap_mode='r'))
 ranking=Ranking(metric,chem,known,device,threads=2)
 return ranking,known,[torch.as_tensor(w[k],device=device)for k in ('mean','transform')]
@torch.inference_mode()
def check(device,name,rank,known,whiten):
 f=I/'evaluation'/(name+'.npz');assert sha(f)==LATE[name]
 ids=read(O/'cross_assay'/('integrated_'+name+'.npz'),'origin')['origin']
 ref,proof=original(name,ids,known)
 loc=np.array([5,2,1,34,53,2,0,61,13,84,322,1002])
 ix=ids[loc];assert ix.max()<4096
 g=read(I/'evaluation'/(name+'_features.npz'),'molecule','graph','language')
 fp=read(f,'five')['five'][ix];x=np.column_stack((g['graph'][ix],g['language'][ix])).astype('f')
 latent=g['molecule'][ix]
 normal=transform(torch.as_tensor(x,device=device),*whiten)
 d=read(O/'metric/metric_overlap'/name/'m000000.npz','ids','features')
 raw=d['ids'][ix];v=d['features'][ix]
 tic=time.time()
 def call(rows):
  return rank.rank(fp[rows],latent[rows],normal[rows],raw[rows],v[rows],ref['strict_restricted'][loc[rows]],ref['registered'][loc[rows]])
 z=call(slice(None))
 stamp('seconds',round(time.time()-tic,2))
 sample=call(slice(0,1));out={}
 for label in ['specific','committee']:
  key='specific_2_paired'if label=='specific'else'full_specific_rescue_2_paired'
  expected=read(O/'offer_orders'/name/(key+'.npz'))
  assert np.array_equal(expected['origin'],ids)
  out[label]={k:int(np.sum(row!=expected[k][loc]))for k,row in z[label].items()}
  out[label]['gap']=float(abs(z[label+'_confidence']-expected['confidence'][loc]).max())
  out[label]['reorder']=sum(int(np.sum(sample[label][k][0]!=row[0]))for k,row in z[label].items())
 out['bridge']=int(np.sum(z['bridge']!=ref['bridge'][loc]))
 for k,values in z['response'].items():
  t=read(O/'offer_scores'/(k+'_33517')/(name+'.npz'),'ids','logits2','query2')
  out[k+'_errors']=dict(ids=int(np.sum(t['ids'][ix]!=z['ids'])),maxlog=float(abs(t['logits2'][ix]-values[0]).max()),
     gate=float(abs(t['query2'][ix]-values[1]).max()))
 stamp(name,out)
 for key in ('specific','committee'):
  for method in ('refine','sparing','reorder'):assert out[key][method]==0,(name,key,method)
 assert out['bridge']==0
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--dev',default='cuda')
 args=p.parse_args();dev=args.dev
 assert LOCAL and SCOPE=='publication'
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 if dev=='cuda':torch.cuda.set_per_process_memory_fraction(.31)
 rank,known,whiten=load_base(dev)
 results={k:check(dev,k,rank,known,whiten)for k in LATE}
 tag='offer_service_validation_'+dev;f=F/'offer_delivery'/(dev+'.json')
 if (J/(tag+'.json')).is_file():verified(tag);return
 write(f,results);done(tag,[f],manifest=CARD,validation=sha(Path(__file__)),identity=rank.info)
if __name__=='__main__':main()
