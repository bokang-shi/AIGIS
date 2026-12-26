"""Check PBS records against the independently reconstructed training masks.

A receipt check authenticates recorded model and prediction digests. It is
not a byte-level check of estimator files that remain on the cluster.
"""
from wide_inputs_audit18 import *
from factorial18 import REMOTE

def proof():
 authenticated()
 meta=jread(H/'wide_audit_inputs.json')
 assert meta['guard']==GATE_SHA and meta['axis']==FULL and meta['sources']==sha(INDEX)==CERT
 assert meta['code']==sha(H/'wide_inputs_audit18.py')
 assert meta['required']==sha(H/'opportunity_sources.json')
 for name,v in meta['outputs'].items():assert v==sha(H/f'wide_audit_{name}.tsv')
 return table(H/'wide_audit_samples.tsv'),meta

def compare(name,fold,block,root,sample,meta,link):
 batch=sample[(sample.panel==name)&(sample.held_fold==fold)&(sample.pfam_block==block)]
 assert len(batch)==1
 q=batch.iloc[0].to_dict()
 reg=next(v for v in meta['inputs']if v['panel']==name)
 proc=root/f'journal/wide_{name}.json'
 fp=root/f'journal/widecross_{name}_{fold}_{block}.json'
 assert name in HELD and proc.exists() and fp.exists()
 original=jread(proc);job=jread(fp)
 x=original['spec']
 assert x['inventory']==CERT and x['axis']==FULL and x['hash']==reg['source']and x['size']==reg['rows']
 assert x['code']==sha(H.parent/'engine/wideprep18.py')
 assert x['bank']['bank']==sha(REG/f'date/deploy/{name}.npz') and x['prior']==sha(REG/f'date/presence/{name}.npz')
 assert x['links']==link and original['columns']==119
 sig=job['basis']
 for key in ('panel','held_fold','pfam_block','train','positive','measured','decisions','test','anchors','anchor_hash','sample_hash','targets'):
  assert q[key]==sig[key],(key,q[key],sig[key])
 assert sig['code']==sha(H.parent/'engine/widecross18.py')and sig['train_code']==sha(H.parent/'engine/widefit18.py')
 assert sig['source']==sha(proc) and sig['seed']==26317+fold*23
 assert len(set(sig['columns']))==len(sig['columns'])==106
 assert not any(c.startswith(('gain_','align_random_','align_order_'))for c in sig['columns'])
 assert job['slot']==fold*4+block+1 and job['job']!='local'
 files=job['files']
 assert len(files)==9
 for head in ('report','sign','active','list'):
  for ext in ('txt','json'):
   key=f'publication/models/widecross/{name}/{fold}/{block}/{head}.{ext}'
   assert len(files[key])==64
 dest=f'publication/results/widecross/{name}/{fold}/{block}.npz'
 pred=files[dest];assert len(pred)==64
 path=root.parent/dest
 if path.is_file():assert sha(path)==pred
 return dict(panel=name,fold=fold,block=block,preparation=sig['source'],job=job['job'],slot=job['slot'],release=job['release'],
    receipt=sha(fp),prediction=pred,seconds=job['seconds'],source_columns=len(sig['columns']),targets=sig['targets'],
    predictions_local=path.is_file(),masks_verified=True,anchor_hash=q['anchor_hash'],sample_hash=q['sample_hash'])

def check(root,probe=False):
 sample,meta=proof();records=[]
 link=sha(REG/'geometry/align/links.npz')
 for name in HELD:
  for cf in range(5):
   for tf in range(4):
    f=root/f'journal/widecross_{name}_{cf}_{tf}.json'
    if probe and not f.exists():continue
    info=compare(name,cf,tf,root,sample,meta,link)
    records.append(info)
 stamp(len(records),'batch records match independently reconstructed masks')
 if probe:return
 assert len(records)==40
 dest=H/'wide_audit_receipts.tsv'
 sc._save(dest,records)
 logjson(H/'wide_audit_receipts.json',dict(source=sha(H/'wide_audit_inputs.json'),inputs=sha(H/'wide_audit_samples.tsv'),
    guard=GATE_SHA,axis=FULL,code=sha(Path(__file__)),checked=len(records),output=sha(dest),
    detail='Training masks and source digests checked. Model and candidate score bytes outside this archive remain private.'))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions are required')
 ap=argparse.ArgumentParser()
 ap.add_argument('--root',type=Path,default=REMOTE)
 ap.add_argument('--probe',action='store_true')
 args=ap.parse_args();check(args.root,args.probe)
