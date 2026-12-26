"""Independent Prediction and Joint Prediction through 2024. Private development workflow."""
import argparse,sys,os,time,json
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/k)for k in ('renewal','residual')]
from renewal import live18 as live
from portable18 import collision
import response_api18 as response
from response_api18 import sha,check
SIGNED='ada1bb04152caceb3d8b340fdd0eba1c3bdf4ba29f3c5769e83a44de27a9dd32'
PACK='1a301bb530f50a0223eb137d44752e233d4fb3cc696be62d63b38da549f6379c'
INDEPENDENT=tuple(response.ROUTES)
JOINT=('consensus','tail')
A='aa12b3621910ae71d51acb017f564fa0f5d628a2e4087a908c2d5f75bb588649'
B='1a6ff8ce90cc48577b02a48da78f2ae9b2046a9780ad1b48035373af0ddf5d28'
def check_code():
 check(__debug__ and 'paths18'not in sys.modules,'Clean research process required')
 check(sha(Path(live.__file__))=='4d87bd003394e90a4956d77f4325d3f249bf5ca14be667178ca2d7a9c9d86ebd','Parent workflow')
 check(sha(Path(response.__file__))=='1987a5734ff60dba6d4039398c7bc8f425b65dd72043070a11201001fe7b2e0c','Unexpected response version')
 check(Path(sys.modules[collision.__module__].__file__).resolve()==H.parent/'renewal/portable18.py','Collision helper mismatch')
 check('joint_broad_identity18'not in sys.modules,'Parent must load its own identity module first')
def rank(app,adapter,service,engine,items,mode,gold=None):
 package=app.library(items)
 pred=app.forecast(package,reference=False,independent=True)
 anchor=app.deliver(package,pred,'protected','union_balanced')
 slots=package['batch']['position']
 for r in anchor:r.update(refresh_eligible=False,response_eligible=False,peer_eligible=False,applied='historical')
 if gold is not None:check(slots==list(range(len(items))),'Qualification mismatch')
 if not slots:return anchor
 views=live.views(app,package,pred)
 _,fp,key,alt=package['batch']['entries']
 flags=collision(fp,key,alt,adapter.screen)
 ok=np.flatnonzero(~flags.any(1))
 if gold is not None:check(len(ok)==len(items),'Registered example overlap')
 for i in np.flatnonzero(flags.any(1)):anchor[slots[i]]['refresh_veto']=flags[i].tolist()
 if not len(ok):return anchor
 if engine is not None:
  z=engine.apply(service,views[ok],fp[ok],np.asarray(key)[ok],np.asarray(alt)[ok])
  outputs=dict(z.signed,**{k:z.orders[k]for k in JOINT})
  previous=z.previous;ids=z.ids;veto=z.veto;linked=z.linked
  check(np.array_equal(outputs['recovery'],z.orders['independent']),'Independent control changed')
 else:
  previous,_,ids,x,s=adapter.apply(views[ok],fp[ok])
  outputs,_,veto=service.rerank(previous,views[ok],ids,x,s,fp[ok])
  linked=np.zeros(len(ok),bool)
 if gold is not None:
  check(np.array_equal(gold['keys'],np.asarray([key for key,_ in items])),'Fixture IDs')
  check(np.array_equal(gold['linked'],linked)and not veto.any(),'Fixture eligibility')
  for k,a in outputs.items():
   n=int((a!=gold[k]).sum());print('matched',k,a.size-n,'of',a.size,flush=True)
   check(n==0 and a.shape==gold[k].shape,'Mismatch '+k)
 old,obs,trace=pred
 selected=old['protected']['union_balanced'].copy();selected[ok]=outputs[mode]
 out=app.deliver(package,({**old,'protected':{**old['protected'],'union_balanced':selected}},obs,trace),'protected','union_balanced')
 acc=app.parent.service.acc
 for j,i in enumerate(ok):
  row=out[slots[i]];previous_row=anchor[slots[i]]
  row['options']=dict(previous_row['options'])
  row['historical']=previous_row['order'];row['update']=acc[previous[j]].tolist()
  row['options']['updated_challenger']=row['update']
  for k,v in outputs.items():row['options'][('joint_'if k in JOINT else 'signed_')+k]=acc[v[j]].tolist()
  row.update(refresh_eligible=True,response_eligible=not bool(veto[j]),peer_eligible=bool(linked[j]))
  row['applied']='updated_challenger'if veto[j]else ('recovery'if mode in JOINT and not linked[j]else mode)
  row['independent_order']=row['options']['signed_recovery']
  row['order_differs_from_recovery']=row['order']!=row['independent_order']
  if engine is not None:
   row['qualifying_peers']=int(np.sum((z.peers[j]>=0)&(z.edge[j,:,0]>.33)))
  if veto[j]:row['response_veto']='historical fingerprint match'
  for r,entry in enumerate(row['ranked']):
   t=int(entry['reviewed_index']);name=acc[t]
   check(t==outputs[mode][j,r]and name==entry['uniprot'],'Unaligned annotation')
   entry['registered_in_2024']=bool(adapter.seen[t])
   entry['outside_independent_pool']=not bool(np.any(ids[j]==t))
   entry['independent_position']=row['independent_order'].index(name)+1 if name in row['independent_order']else None
   if engine is not None:
    which=np.flatnonzero(z.picks[j]==t)
    entry['peer_votes_for_gated_pick']=int(z.votes[j,which[0]])if len(which)else None
  if mode=='tail':check(row['order'][:5]==row['independent_order'][:5],'First five changed')
  anchor[slots[i]]=row
 return anchor
def main():
 check_code()
 cli=argparse.ArgumentParser(description=__doc__)
 cli.add_argument('--input',type=Path);cli.add_argument('--output',type=Path)
 cli.add_argument('--smoke',action='store_true')
 cli.add_argument('--strategy',choices=INDEPENDENT+JOINT,default='recovery')
 args=cli.parse_args();before=time.time()
 root=Path(os.environ['RUN']);rel=os.environ['REL'];job=os.environ['PBS_JOBID']
 folder=root/'workstation';bank=folder/'residual'
 mode=args.strategy;joint=mode in JOINT
 if args.smoke:
  p=folder/'renewal/fixture.tsv';fa=bank/'response_check.npz';fb=folder/'community/smoke.npz'
  check(sha(p)==live.TEST and sha(fa)==A and sha(fb)==B,'Fixture signature')
  with np.load(fa,allow_pickle=False)as f:gold=dict(f)
  with np.load(fb,allow_pickle=False)as f:
   check(np.array_equal(f['query'],gold['keys'])and np.array_equal(f['independent'],gold['recovery']),'Fixture join')
   gold.update({k:f[k]for k in (*JOINT,'linked')})
  target=root/'publication/reports/examples'/('community_'+rel+'.json')
 else:
  p=args.input;target=args.output;gold=None
  check(p and p.is_absolute()and p.is_file()and target and target.is_absolute()and
       target.resolve().parent==root/'private-results'and target.suffix=='.json','Private input/output required')
 check(not target.exists(),'Output exists')
 threads=int(os.environ.get('THREADS',4));torch.set_num_threads(threads)
 app,adapter=live.build(root,folder/'renewal',threads)
 use=joint or args.smoke
 # The signed parent validates the origin of each Joint component. It must
 # populate sys.modules from its own sealed bundle before this extension.
 if use:
  source=Path(sys.modules['joint_broad_identity18'].__file__).resolve()
  expected=root/'publication/bundles/library-2854b6ff99e84e7c/code/evaluation/joint_broad_identity18.py'
  check(source==expected and sha(source)=='d7de898edb0b8113c91f0cdd5b5182314945f09afa372dcd7056d2a5482a9690','Unexpected canonicalizer')
  import portable_graph18 as peer
  check(Path(peer.__file__).resolve()==H/'portable_graph18.py'and peer.identity is sys.modules['joint_broad_identity18'],'Graph package')
 engine=peer.Consensus(folder/'community',PACK,adapter,SIGNED)if use else None
 service=(peer.capture(response.Response)if use else response.Response)(bank,SIGNED,root/'inputs/training/prints.npy',adapter)
 items=app.parent.reader(p)
 rows=rank(app,adapter,service,engine,items,mode,gold)
 for (label,_),r in zip(items,rows,strict=True):
  check(label==r['query_id']and len(r['order'])==len(set(r['order']))==10,'Invalid order')
  check([e['uniprot']for e in r['ranked']]==r['order'],'Inconsistent metadata')
 data=dict(mode='Joint Prediction'if joint else 'Independent Prediction',architecture='1.0',development=True,through=2024,catalogue=20429,
       strategy=mode,rows=len(rows),eligible=sum(r['response_eligible']for r in rows),with_peers=sum(r['peer_eligible']for r in rows),
       parent=live.PARENT,update=live.PACK,response=SIGNED,graph=PACK if use else None,source=sha(Path(__file__)),release=rel,job=job,
       input_sha256=sha(p),seconds=time.time()-before,results=rows)
 target.parent.mkdir(exist_ok=True,parents=True)
 payload=json.dumps(data,indent=1,allow_nan=False)
 with target.open('x',encoding='utf8')as f:f.write(payload)
 if args.smoke:
  proof={k:v for k,v in data.items()if k!='results'}
  proof.update(checked=len(rows)*10*5,files={str(target.relative_to(root)):sha(target)},utc=time.strftime('%FT%TZ',time.gmtime()))
  with (root/'publication/journal'/('community_raw_'+rel+'.json')).open('x',encoding='utf8')as f:json.dump(proof,f,indent=1)
 print('written',len(rows),sha(target),flush=True)
if __name__=='__main__':main()
