"""Run the original development research branch on CX3. All inference routes use PBS.

--fixture uses 24 archived activations. --connected selects a 54-row
fixture with strong chemical relationships. --live and --input
use the complete raw predictor with the existing CUDA environment. A user
input is a private two-column UTF-8 TSV. Outputs are always under Home.
"""
import os,sys,time,csv,json,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'joint'))
from confusion_source19 import use
DEPS=('8bc3f39a4814f268','5057377dcf3a0b3d','2d3752026daac012')
def boot():
 for rel in DEPS:
  release=use(rel)
  if rel==DEPS[0]:sys.path.insert(1,str(release/'independent'))
 sys.path.insert(1,str(release/'series'))
 import serve_path19 as service
 import reconciled19 as routing
 from library_policies19 import Forest
 return service,routing,Forest
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def order_sha(y):return hashlib.sha256(np.ascontiguousarray(y,dtype='<i4').tobytes()).hexdigest()
def data(f):
 with f.open(encoding='utf-8-sig',newline='')as h:
  reader=csv.DictReader(h,delimiter='\t')
  if sorted(reader.fieldnames)!=['query_id','smiles']:raise ValueError('Columns query_id and smiles required')
  rows=list(reader)
 keys=[v['query_id'].strip()for v in rows]
 strings=[v['smiles'].strip()for v in rows]
 if not all(keys)or not all(strings)or not keys or len(set(keys))!=len(keys):raise ValueError('Incomplete or repeated query IDs')
 return keys,strings
def run(args):
 assert __debug__ and os.environ.get('PBS_JOBID') and (args.fixture or args.input or args.connected)
 assert not (args.fixture and args.input)
 start=time.monotonic()
 service,api,Forest=boot()
 root=Path(os.environ['XIX'])
 job=os.environ['PBS_JOBID'];rel=os.environ['REL']
 method='raw'if args.input else 'smiles'if args.live else 'activations'
 path=root/('private-results'if args.input else 'results')/'series/campaign'/method/rel/job
 path.mkdir(parents=True,exist_ok=False)
 import reconciled_check19 as rc
 import connected_parity19 as cp
 import supplied_menu19 as menus
 import supplied_check19 as sc
 sc.checked()
 rc.checked()
 raw=service.act.installed()
 threads=min(6,raw.THREADS)
 torch.set_num_threads(threads);torch.set_num_interop_threads(1)
 forest=Forest(root/'inputs/joint/portable_service/fold0',service.act.app.PROJECT,threads=threads)
 model=service.load(root/'workstation',Path(os.environ['WORK'])/'phase17/input/measured.npy',os.environ['TMPDIR'],threads)
 assert np.array_equal(forest.app.ok,model.model.codes[:-1]>=0)
 if args.input or args.live:live,axis=service.initialize(raw,model,threads,forest)
 t=time.monotonic()
 if args.input:
  keys,strings=data(args.input)
  packet,ind=live.independent(strings,args.batch)
 else:
  if args.connected:
   fixture=raw.read(raw.checked(root/'workstation/joint/connected54/cases.npz',cp.FIXTURE))
  else:fixture=raw.fixture()
  assert raw.CASE=='f1307e588a15141bb1828313a5fbb54a2a81dc31a70ca483abb8678edb14700a'
  strings=fixture['smiles'].tolist()
  assert len(strings)==(54 if args.connected else 24)
  packet,ind=(live.one(strings,0)if args.live else service.activation(raw,fixture,model,threads))
 first=time.monotonic()
 print('INDEPENDENT',len(strings),round(first-t,3),list(ind),flush=True)
 run=api.infer(forest,strings,packet,average_full=ind['average_full'],average_ordering=ind['average_ordering'])
 adaptive=menus.predict(run,packet,average_ordering=ind['average_ordering'])
 assert not (set(adaptive)&set(run.orders))
 combined={**run.orders,**adaptive}
 finish=time.monotonic()
 print('JOINT',round(finish-first,3),run.speakers,list(combined),flush=True)
 rec=dict(job=job,release=rel,engine=DEPS,method=method,service=service.SERVICE,consumer=sha(Path(api.__file__)),
   script=sha(Path(__file__)),code=sha(Path(service.__file__)),forest=service.act.app.PROJECT,query_outcomes=0,
   allocation=sha(Path(menus.core.__file__)),supplied=sha(Path(menus.__file__)),alternatives=list(adaptive),
   queries=len(strings),independent_seconds=first-t,joint_seconds=finish-first,setup_seconds=t-start,
   eligible=int(run.eligible.sum()),active=int(run.active.sum()),guard=int(run.guard.sum()))
 if args.input:
  assert args.policy in combined
  records=[dict(query_id=k,independent=axis[ind['average_ordering'][i]].tolist(),balanced=axis[ind['average_ordering_balanced'][i]].tolist(),
    screen=axis[ind['average_ordering_screen'][i]].tolist(),conservative=axis[ind['average_full_screen'][i]].tolist(),
    joint=axis[combined[args.policy][i]].tolist(),policy=args.policy,eligible=bool(run.eligible[i]),peer_guard=bool(run.guard[i]))for i,k in enumerate(keys)]
  target=path/'predictions.json'
  with target.open('x',encoding='utf8')as f:json.dump(records,f,allow_nan=False)
  rec.update(input=sha(args.input),output=sha(target),policy=args.policy)
 else:
  signed=dict(high='8d7936cab709db9c1a47c06056676a0121f42a21b1fcc2133f9ed401573f9d32',
   average_ordering='d70fbb95b8904345b3b7fa4fbeeaef9f3ece9de0a16805387605e61f764ef7d7',
   average_full='c166ddb01d84a419e8f0937a848ba31dcbb495d926a4ba8a275cf54827bc2690',
   average_full_screen='5f17cef0ddd5681b13a51eed508c16f93f97fef607b0632ca645a264200b7f66')
  check=cp if args.connected else rc
  extra={'df5d0ce6adb5132cfa3dd7282613d79d43a43f1af5432a0529321530f1d49d7a': {'average_full_screen': '7ea5765bb54ea2517269a9453a3c854e665bc062a8b9ac0bb170314b2dfd0cec', 'average_ordering': '56f43b133ad4de8f9b3e1937d1667fd097d9c2fce1638cf5a6cd8bbb1d686c4a', 'average_ordering_balanced': 'b4a95b46897a75a17a476d996a8ab2e061ba2bcd80d81cb7530b2dbec468a019', 'average_ordering_screen': '5484a62b48809357ad1d5d877fb572e96fb15af70cc4767a225255e8252d892a'}, 'f1307e588a15141bb1828313a5fbb54a2a81dc31a70ca483abb8678edb14700a': {'average_full_screen': '5f17cef0ddd5681b13a51eed508c16f93f97fef607b0632ca645a264200b7f66', 'average_ordering': 'd70fbb95b8904345b3b7fa4fbeeaef9f3ece9de0a16805387605e61f764ef7d7', 'average_ordering_balanced': 'ca6718763493343b441cc18f8a1e09148d3d474f32c56946bfd3617d60b16e7b', 'average_ordering_screen': '6945757fa8e6d7c3877bf7d37946ff74f4321eb9e21bf6bede8272416ef16428'}}[check.FIXTURE]
  signed.update(extra)
  validation=check.fixture(fixture['rows'],packet,run,average_full=ind['average_full'],average_ordering=ind['average_ordering'],strict=False)
  menu_check=sc.fixture(fixture['rows'],packet,run,average_full=ind['average_full'],average_ordering=ind['average_ordering'],policies=adaptive,strict=False)
  rec.update(check=validation,menu_check=menu_check)
  received={k:order_sha(v)for k,v in ind.items()}
  if args.connected:
   exact={k:rc.digest(ind[k])==cp.EXPECTED[v] for k,v in [('high','independent'),('average_ordering','input_average_ordering'),('average_full','input_average_full')]}
  else:exact={k:signed[k]==h for k,h in received.items()}
  exact.update({k:received[k]==h for k,h in extra.items()})
  print('PARITY',exact,flush=True)
  p=path/'issued.npz'
  with p.open('xb')as f:np.savez_compressed(f,q=fixture['rows'],**ind,**{'joint_'+k:v for k,v in combined.items()},
     baseline=run.reference,eligible=run.eligible,guard=run.guard,active=run.active,peak=run.peak,native=packet.native)
  rec.update(input=check.FIXTURE,output=sha(p),orders=received,exact=exact,joint={k:order_sha(v)for k,v in combined.items()},
    changed={k:int((v!=ind['high']).sum())for k,v in ind.items()},same_input=bool(np.array_equal(packet.fp,fixture['packed'])))
 receipt=path/'receipt.json'
 with receipt.open('x',encoding='utf8')as f:json.dump(rec,f,allow_nan=False,indent=2,sort_keys=True)
 print('SEALED',sha(receipt),flush=True)
 if not args.input:
  print('CHECK',validation['tests'],'deviations',validation['drift'],'exact slots',validation['exact_slots'])
  print('OPTIONAL',menu_check['exact_slots'],menu_check['drift'])
  if not args.live:
   assert rec['same_input']and all(exact.values())
   sc.fixture(fixture['rows'],packet,run,average_full=ind['average_full'],average_ordering=ind['average_ordering'],policies=adaptive,strict=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 targets=p.add_mutually_exclusive_group(required=True)
 targets.add_argument('--fixture',action='store_true')
 targets.add_argument('--connected',action='store_true')
 targets.add_argument('--input',type=Path)
 p.add_argument('--live',action='store_true')
 p.add_argument('--batch',type=int,default=16)
 p.add_argument('--policy',default='lead_body',help='lead_body, adaptive, first_locked, confidence or another registered Joint policy')
 run(p.parse_args())
