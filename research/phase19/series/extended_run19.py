"""CX3 research inference with a temporal ranking, guarded options and Joint enrichment."""
from pathlib import Path
import os,sys,time,json,hashlib,argparse
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'joint'))
from confusion_source19 import use
from time_expected19 import TIMING,CHECKS,EXPANDED
MOVERS='cc464c85fb843f8c062b6064d10d616b5f8b096e5a5d7d4287bdd2de1e561818' 
from types import SimpleNamespace as NS
PREFIX='eecd6884b7e466a5'
TEST='6b0f81fdbffa2be2465b9394aa29b4e1ef081acdd2dbd94312e31a32d69dc958'
PIN={54: {'addresses': 'c4e19e861ea33be1df64a180fde0d5be66ced2e442e028d922978d89084301df', 'ballots': '4b9ea38ba2bbfc5126144f6c6487a48a5e587a8f363c7f06010a95cb31936581', 'count': 54, 'prior': 'bd56f48d668d4577dbdfe261cbccb28cb1536627001d887d86011d0e9f9861d3', 'tests': {'direct_only': {'changed': 0, 'digest': 'bd56f48d668d4577dbdfe261cbccb28cb1536627001d887d86011d0e9f9861d3'}, 'exposure': {'changed': 0, 'digest': 'bd56f48d668d4577dbdfe261cbccb28cb1536627001d887d86011d0e9f9861d3'}}}, 112: {'addresses': 'accf949c09ff35cbad580fcc5fdec0fe25c6dbfc5c66534b0734f231cd016f7d', 'ballots': 'b5311d1850880e21031ff99f9390e83b251d2f5bc1931328071d8fffb50121e6', 'count': 112, 'prior': '46dd07584e0ff6a74d5226be7d995dfdfb4fd18055f80164a21ae8516b4749f9', 'tests': {'direct_only': {'changed': 0, 'digest': '46dd07584e0ff6a74d5226be7d995dfdfb4fd18055f80164a21ae8516b4749f9'}, 'exposure': {'changed': 2, 'digest': '194360d74a310e2d4013e265f4c5c9daa975b6399dcb1dea026054f288522e2d'}}}}
LISTING='21cb12ba1b1afa239c42bf0a33aaa0d6db5f79bc8da7fb6af0ce1b0c0521cad8'
def connect():
 folder=use(PREFIX)
 sys.path.insert(1,str(folder/'series'))
 import serve_campaign19 as head
 previous,routing,Forest=head.boot()
 import connected_parity19 as cp
 import supplied_menu19 as menus
 import clock_path19 as service
 sys.path.insert(1,str(HERE.parent/'chronology'))
 from clock_service19 import Clock
 assert head.sha(Path(previous.__file__))=='02c7fcf182288b85617e904074d82ee66319d309c4bd9b63b0d5807fca23d838'
 return head,routing,Forest,service,Clock,cp,menus
def run(args):
 head,routing,Forest,api,Clock,cp,menus=connect()
 import component_lead19 as cl,component_parity19 as check
 import component_tail19 as ct,component_tail_fixture19 as cf
 sys.path.insert(0,str(HERE.parent/'independent'))
 import trade19 as tr,trade_expected19 as te,trade_guard19 as tg,trade_guard_expected19 as tge
 import season_tail19 as season,enriched_head19 as enriched
 assert head.sha(Path(tr.__file__))==te.SOURCE and head.sha(Path(tg.__file__))==tge.SOURCE
 cl.checked();ct.check();season.check();enriched.check()
 if args.input and args.movers:raise ValueError('The fixture flag requires --live or --activations')
 root=Path(os.environ['XIX'])
 job=os.environ['PBS_JOBID'];rel=os.environ['REL']
 key='raw'if args.input else 'live'if args.live else 'activations'
 dest=root/('private-results'if args.input else 'results')/'series/extended'/key/rel/job
 dest.mkdir(parents=True,exist_ok=False)
 start=time.monotonic()
 raw=api.act.installed()
 threads=min(int(raw.THREADS),6)
 torch.set_num_threads(threads);torch.set_num_interop_threads(1)
 forest=Forest(root/'inputs/joint/portable_service/fold0',api.act.app.PROJECT,threads=threads)
 svc=api.load(root/'workstation',Path(os.environ['WORK'])/'phase17/input/measured.npy',os.environ['TMPDIR'],threads)
 assert np.array_equal(forest.app.ok,svc.model.codes[:-1]>=0)
 print('UPSTREAM',time.monotonic()-start,flush=True)
 api.attach(svc,Clock(root,svc,threads))
 if args.live or args.input:live,axis=api.initialize(raw,svc,threads,forest)
 tick=time.monotonic()
 print('CLOCK READY',round(tick-start,2),flush=True)
 if args.input:
  keys,strings=head.data(args.input)
  packet,orders=live.independent(strings,args.batch)
 else:
  src,signature=('component/service/component0.npz',MOVERS) if args.movers else ('connected54/cases.npz',cp.FIXTURE)
  f=raw.read(raw.checked(root/'workstation/joint'/src,signature))
  strings=f['smiles'].tolist()
  if args.live:packet,orders=live.one(strings,0)
  else:(packet,orders),scores,ids=api.activation(raw,f,svc,threads)
 selected=tr.alternatives(packet,orders)
 guarded=tg.guard(packet,orders,selected)
 extended={**selected,**guarded}
 active=set(te.CHECKS)|set(tge.CHECKS)
 assert set(orders).isdisjoint(active)
 for name in sorted(active):
  choice=extended[name]
  np.testing.assert_array_equal(choice[:,:5],orders['admit_true'][:,:5])
  np.testing.assert_array_equal(choice[packet.blocked],orders['admit_true'][packet.blocked])
  if not forest.app.ok[choice].all():raise ValueError('Unsupported receptor')
  orders[name]=choice
 first=time.monotonic()
 assert set(CHECKS).issubset(orders)
 print('INDEPENDENT',len(orders),round(first-tick,2),flush=True)
 outcome=routing.infer(forest,strings,packet,average_full=orders['average_full'],average_ordering=orders['average_ordering'])
 extra=menus.predict(outcome,packet,average_ordering=orders['average_ordering'])
 identity=cl.chemistry.keys(strings,packet.fp)
 ballot=orders['average_ordering']
 base=outcome.orders['lead_body']
 corrected=cl.compose(outcome,packet,ballot,identity=identity,distant=packet.distant)
 suffix=season.compose(outcome,packet,ballot,identity_keys=identity,eligible=forest.app.ok)
 listing=enriched.apply(base,ballot,packet.fp,*identity,~packet.blocked,distant=packet.distant,corrected=corrected)
 extra_rank=ct.apply(outcome.orders['lead_body'],corrected,distant=packet.distant)
 joint={**outcome.orders,**extra,**corrected.orders,'component_rank_one':extra_rank}
 np.testing.assert_array_equal(extra_rank,listing.orders['rank_one'])
 joint.update(listing_first=listing.orders['first_only'],season_direct=suffix.orders['direct_only'],season_count=suffix.orders['exposure'])
 for k in ('listing_first','season_direct','season_count'):
  y=joint[k]
  np.testing.assert_array_equal(np.sort(base,axis=1),np.sort(y,axis=1))
  np.testing.assert_array_equal(y[packet.blocked],base[packet.blocked])
 last=time.monotonic()
 print('JOINT',len(joint),round(last-first,2),flush=True)
 receipt=dict(job=job,release=rel,scenario=key,model=PREFIX,dependencies=head.DEPS,
   n=len(strings),timing=TIMING,has_outcomes=False,seconds=dict(init=tick-start,independent=first-tick,joint=last-first),
   policy_count=[len(orders),len(joint)])
 if args.input:
  assert args.independent in orders and args.joint in joint
  payload=[dict(query_id=k,independent=axis[orders[args.independent][i]].tolist(),joint=axis[joint[args.joint][i]].tolist())for i,k in enumerate(keys)]
  p=dest/'predictions.json'
  with p.open('x',encoding='utf8')as file:json.dump(payload,file,allow_nan=False)
  receipt.update(input=head.sha(args.input),output=head.sha(p),independent=args.independent,joint=args.joint)
 else:
  matched={k:head.order_sha(orders[k])==h for k,h in (EXPANDED if args.movers else CHECKS).items()}
  def digest(v,dtype='<i2'):return hashlib.sha256(np.ascontiguousarray(v,dtype).tobytes()).hexdigest()
  ref=PIN[len(f['rows'])]
  assert digest(f['rows'],'<i8')==ref['addresses']==te.ROWS[len(f['rows'])]
  target={**(te.EXPANDED if args.movers else te.CHECKS),**(tge.EXPANDED if args.movers else tge.CHECKS)}
  matched.update({name:head.order_sha(orders[name])==h for name,h in target.items()})
  matched['ballots']=digest(ballot)==ref['ballots']
  matched['base']=digest(base)==ref['prior']
  for name,obj in ref['tests'].items():matched['season_'+name]=digest(suffix.orders[name])==obj['digest']
  if args.movers:matched['listing_first']=digest(joint['listing_first'])==LISTING
  receipt['movement']={k:int(np.any(orders[k]!=orders['admit_true'],axis=1).sum())for k in sorted(target)}
  receipt['movement'].update({k:int(np.any(joint[k]!=base,axis=1).sum())for k in ('listing_first','season_direct','season_count')})
  receipt['component']=check.fixture(f['rows'],packet,outcome,corrected,average_ordering=orders['average_ordering'],distant=packet.distant,strict=False)
  matched['joint_component']=receipt['component']['matched']
  receipt['tail']=cf.fixture(f['rows'],outcome,corrected,extra_rank,distant=packet.distant,strict=False)
  matched['tail']=receipt['tail']['matched']
  if not args.movers:
   z=raw.read(raw.checked(root/'workstation/study_series/timeA/parity.npz',TEST))
   np.testing.assert_array_equal(z['q'],f['rows'])
   if not args.live:
    n=len(ids)
    ix=np.full((n,2638),-1,'i2');x=np.arange(n)[:,None]
    ix[x,z['ids']]=np.arange(72)
    j=ix[x,ids]
    assert j.min()>=0
    np.testing.assert_array_equal(z['ids'][x,j],ids)
    fixed=np.where(ids>=0,z['score'][x,j],0.)
    maximum=float(np.max(abs(fixed-scores)))
    print('EFFECT',maximum,np.percentile(abs(fixed-scores),[50,95,99]),flush=True)
    receipt.update(maximum=maximum)
   matched['prior']=bool(np.array_equal(orders['average_ordering'],z['average_ordering']))
  p=dest/'orders.npz'
  with p.open('xb')as file:np.savez_compressed(file,q=f['rows'],**orders,**{'joint_'+k:v for k,v in joint.items()})
  same=bool(np.array_equal(packet.fp,f['packed']))
  receipt.update(output=head.sha(p),matches=matched,same_input=same,fixture=signature)
  print('MATCH',matched,flush=True)
 path=dest/'receipt.json'
 with path.open('x',encoding='utf8')as file:json.dump(receipt,file,allow_nan=False,sort_keys=True,indent=1)
 print('RECEIPT',head.sha(path),flush=True)
 if not args.live and not args.input:
  assert (args.movers or maximum<3e-4)and all(matched.values())and same
if __name__=='__main__':
 p=argparse.ArgumentParser()
 group=p.add_mutually_exclusive_group(required=True)
 group.add_argument('--activations',action='store_true')
 group.add_argument('--live',action='store_true')
 group.add_argument('--input',type=Path)
 p.add_argument('--independent',default='admit_true')
 p.add_argument('--movers',action='store_true')
 p.add_argument('--joint',default='listing_first')
 p.add_argument('--batch',type=int,default=16)
 run(p.parse_args())
