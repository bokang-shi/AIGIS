"""Portable Phase XVII inference on development molecules with unchanged frozen CPU/GPU components.
Outputs preserve the exact legacy identities before any expanded-axis lookup.
"""
from panel18 import *
from pathlib import Path
import argparse
import torch
def predictor_init():
 from aigis.phase17.stacked import Predictor
 from aigis.phase17.competition import Challenge
 last=Path(os.environ['LAST']);assets=W/'resources';folder=last/'incumbent'
 check=folder/'challenge/checks.json';manifest=folder/'models/fold0/independent.json'
 assert sha(check)=='acd303525c272622b09e9324a3df702e65ec7f4f0845f6cea6d604016b217160'
 assert sha(manifest)==load(last/'receipts/live.json')['index']
 for k,h in load(check).items():assert sha(check.parent/k)==h
 src=W/'phase17/input';local=W/'private/r16/core'
 pred=Predictor(assets,manifest,device='cuda:0',w_cache=src/'graph_cache',threads=TH)
 pred.with_memory(src/'development.npz',src/'measured.npy',competition=Challenge.load(check.parent/'fold0'))
 pred.with_witness(assets/'phase15_promotion_2026-12-20/witness/full')
 pred.with_local(local/'forests/solo01',local/'tuned/solo_r1/map.npz',fold=-1)
 assert np.array_equal(pred.axis.accession.to_numpy(),axis()['legacy_acc'])
 assert np.array_equal(pred.model.history.eligible,axis()['legacy_ok'])
 return pred
def replay(pred):
 last=Path(os.environ['LAST']);ref=load(last/'receipts/live.json')
 fixture=[]
 for mol,expected in ref['checks'].items():
  got=pred.predict(mol)
  ids=[int(x['protein_index'])for x in got];order=[x['before_dose']for x in got]
  fixture.append(dict(identical_ids=ids==expected['ids'],identical_dose=order==expected['positions'],ids=ids,positions=order,reference=expected['ids']))
  stamp('legacy fixture',fixture[-1]['identical_ids'],fixture[-1]['identical_dose'])
 return fixture
def evaluate(pred,name,span,block):
 E=I/'evaluation';u=read(E/(name+'.npz'),'smiles','five');v=read(E/(name+'_features.npz'))
 assert str(v['panel_sha256'])==sha(E/(name+'.npz'))
 dest=O/'production'/name;paths=[];bench=[]
 for i in range(span[0],min(len(u['smiles']),span[1]),block):
  sl=slice(i,min(i+block,span[1],len(u['smiles'])));s=u['smiles'][sl].tolist()
  path=dest/(f'block_{sl.start:05d}_{sl.stop:05d}.npz')
  paths.append(path)
  if path.is_file():
   rec=read(path,'ids','rows','seconds')
   assert np.array_equal(rec['rows'],np.arange(sl.start,sl.stop))and len(rec['ids'])==len(s)
   continue
  t0=time.time();rank=pred._score(s)
  assert rank.ids.shape==(len(s),10)and (np.diff(np.sort(rank.ids,axis=1),axis=1)>0).all()
  assert np.isfinite(rank.entry).all()and np.isfinite(rank.priority).all()
  assert np.all(axis()['legacy_ok'][rank.ids])
  took=time.time()-t0
  save(path,reference='frozen_supported_fold0',rows=np.arange(sl.start,sl.stop),ids=rank.ids,order=axis()['legacy_to_row'][rank.ids],before=rank.before,entry=rank.entry,priority=rank.priority,admission=rank.admission_slots,seconds=took)
  bench.append(took)
  stamp('scored',name,i,len(s),round(took,3),round(torch.cuda.max_memory_allocated()/2**30,2))
 return paths,bench
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--verify',action='store_true');ap.add_argument('--panel',default='offaxis');ap.add_argument('--part',type=int,default=4096);ap.add_argument('--block',type=int,default=32);ap.add_argument('--offset',type=int,default=0)
 args=ap.parse_args();torch.set_num_threads(TH)
 stamp('torch',torch.__version__,torch.cuda.get_device_name(),np.__version__)
 pred=predictor_init()
 if args.verify:
  test=replay(pred)
  path=F/'frozen_parity.json';write(path,dict(fixture=test,numpy=np.__version__,gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()))
  assert all(x['identical_ids'] and x['identical_dose']for x in test),test
  f,b=evaluate(pred,'offaxis',(0,16),16)
  b0=read(f[0]);t=read(I/'evaluation/offaxis.npz','smiles','five')
  live=pred.encoder.encode(t['smiles'][:3].tolist());assert np.array_equal(live.packed,t['five'][:3])
  w=pred._score(t['smiles'][:1].tolist());assert np.array_equal(w.ids[0],b0['ids'][0])
  done('parity18',[path]+f,batch_seconds=b,peak=torch.cuda.max_memory_allocated(),stable=True);return
 start=(SLOT-1)*args.part+args.offset
 f,b=evaluate(pred,args.panel,(start,start+args.part),args.block)
 assert f
 done('official_'+args.panel+'_'+str(SLOT),f,block_seconds=b,peak=torch.cuda.max_memory_allocated())
if __name__=='__main__':main()
