"""CX3 CPU batch deployment for the signed historical alignment models."""
from pathlib import Path
import argparse,sys,os,time,json,hashlib,gc
import numpy as np
from alignment_runtime18 import Alignment,verified,SCORES,check,read,digest,residue,meta,encode,decode,AXIS,GUARD

HERE=Path(__file__).resolve().parent
LOCAL='RUN'not in os.environ
ROOT=Path(os.environ.get('RUN',Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'))
INPUT=ROOT if LOCAL else ROOT/'inputs'
WORK=ROOT if LOCAL else ROOT/'workstation'
DATA=ROOT.parent/'phase17_2026-12-20/protein'if LOCAL else INPUT/'training'
BANK=INPUT/'evaluation/alignment'
MAP=INPUT/'registry/full'
FULL=WORK/'registry/full/transfer'
LAYOUT=HERE/'pair_projection.json'
PLAN=HERE/'alignment_delivery.json'
PUBLICATION=ROOT/'publication'
THREADS=int(os.environ.get('THREADS',2))
SLOT=int(os.environ.get('SLOT',1))
PANELS=('family1','prot0')
if LOCAL:sys.path.append(str(ROOT.parent/'phase11/2026-12-12/lib'))
def log(*msg):print(time.strftime('%FT%TZ',time.gmtime()),*msg,flush=True)
def atomic(file,owner):
 file.parent.mkdir(exist_ok=True,parents=True)
 part=file.with_name(file.name+'.tmp'+str(os.getpid()))
 with part.open('wb')as f:owner(f)
 part.replace(file)
def release(receipt):
 plan=meta(PLAN)
 check(digest(PLAN)==receipt and plan['axis']==AXIS and plan['guard']==GUARD,'Unrecognized delivery')
 check(tuple(plan['panels'])==PANELS and tuple(plan['outputs'])==SCORES,'Unexpected model roles')
 for f,h in plan['code'].items():check(digest(HERE/f)==h,'Changed module '+f)
 return plan
def approved(name,card,model):
 # Read metadata only. The assay labels and training selections are never
 # opened by this worker. Check the veto and its exact gathered order twice.
 h=card['approval']
 guard=INPUT/'evaluation/publication_guard18.npz'
 held=INPUT/f'evaluation/{name}_held.npz'
 check(digest(guard)==GUARD and digest(held)==h['hold'],'Scope')
 key='conservative_'+name+'_query_keep'
 valid=read(guard,key)[key]
 z=read(held,'ix','axis_sha256','study_sha256')
 check(str(z['axis_sha256'])==AXIS and str(z['study_sha256'])==h['study'],'Historical axis')
 ref=BANK/name/'approved.npz'
 check(digest(ref)==card['files'][ref.name],'Approved roster')
 a=read(ref)
 ix=a['ix'];origin=a['origin']
 check(np.array_equal(ix,z['ix'][valid])and np.array_equal(origin,np.flatnonzero(valid)),'Query indices')
 check(str(a['source'])==h['source']and str(a['axis'])==AXIS and str(a['guard'])==GUARD and str(a['fit'])==card['fit'],'Panel')
 check(len(ix)==h['rows']and (np.diff(ix)>0).all()and ix.min()>=0,'Query order')
 path=WORK/f'registry/geometry/delivery/slates/{name}.npz'
 check(digest(path)==h['slate'],'Candidate pool')
 slate=read(path,'ids','query_origin','axis_sha256','source_sha','fit_sha256')
 check(str(slate['axis_sha256'])==AXIS and str(slate['source_sha'])==h['source']
       and str(slate['fit_sha256'])==card['fit']and np.array_equal(slate['query_origin'],origin),'Historical candidates')
 roster=slate['ids']
 check(roster.shape==(len(ix),160),'Nomination depth')
 raw=[]
 for f,k in (('prints.npy','bits'),('molecule.npy','graph')):
  q=DATA/f
  check(digest(q)==model['inputs'][k],f)
  x=np.load(q,mmap_mode='r',allow_pickle=False)
  check(len(x)==240092 and ix.max()<len(x),'Molecular cache')
  raw.append(x)
 return ix,origin,roster,*raw
def destination(name,part):
 target=PUBLICATION/f'results/alignment/{name}/part{part:02d}.npz'
 journal=PUBLICATION/f'journal/align_{name}_{part:02d}.json'
 return target,journal

def job(plan_sha,slot,probe=False):
 if not probe:
  check(not LOCAL and os.environ.get('AIGIS_X18_SCOPE')=='publication'and os.environ.get('PBS_JOBID'),'Publication batch jobs only')
 start=time.monotonic()
 release0=release(plan_sha)
 n=int(release0['parts'])
 check(1<=slot<=n*len(PANELS),'Slot')
 name=PANELS[(slot-1)//n]
 number=(slot-1)%n
 expected=release0['packets'][name]
 target,journal=destination(name,number)
 if journal.is_file()and not probe:
  record=meta(journal)
  check(record['plan']==plan_sha and record['packet']==expected and record['files'][str(target.relative_to(ROOT))]==digest(target),'Existing output')
  log(name,number,'already committed')
  return
 root=BANK/name
 card,model=verified(root,expected)
 ix,origin,roster,raw,sketch=approved(name,card,model)
 rows=np.array_split(np.arange(len(ix),dtype='i4'),n)[number]
 if probe:rows=rows[:217]
 select=ix[rows]
 pools=roster[rows]
 log(name,number,'input',len(select),'ligands')
 estimator=Alignment(root,expected,MAP,FULL,LAYOUT,threads=THREADS)
 log(name,number,'installed',round(time.monotonic()-start,2),'s')
 # Independent feature calibration and primary/decoy scores on the same
 # unseen chemistry. Training arrays, other panels and labels are absent.
 answer=np.empty((len(rows),len(SCORES),160),'i1')
 clipped=np.zeros(len(SCORES),'i8')
 drift=0.
 for j in range(0,len(rows),192):
  sl=slice(j,j+192);q=select[sl]
  scores=estimator.evaluate(raw[q],sketch[q],pools[sl])
  quantized=encode(scores)
  answer[sl]=quantized.transpose(0,2,1)
  clipped+=(np.abs(quantized)==127).sum((0,1))
  if j==0:
   take=np.array([7,0,len(q)-1,4,7,0,4])
   original=scores[take]
   rep=estimator.evaluate(raw[q[take]],sketch[q[take]],pools[sl][take])
   drift=float(np.max(np.abs(original-rep)))
   check(np.array_equal(encode(rep),quantized[take])and drift<1.e-5,'Duplicate and order parity')
   log(name,number,'parity',drift,'elapsed',round(time.monotonic()-start,2))
  if (j//192+1)%16==0:log(name,number,'complete',j+len(q),'elapsed',round(time.monotonic()-start,2))
 check((clipped<max(30,.025*len(rows)*160)).all(),'Estimate saturation')
 if probe:
  log('probe',name,number,residue(answer),clipped.tolist(),round(time.monotonic()-start,2));return
 atomic(target,lambda f:np.savez_compressed(f,scores=answer,columns=np.array(SCORES),row=rows,origin=origin[rows],
   source=card['approval']['source'],panel=name,packet=expected,axis=AXIS,guard=GUARD,plan=plan_sha))
 h=digest(target)
 elapsed=round(time.monotonic()-start,2)
 data=dict(job=os.environ['PBS_JOBID'],release=os.getenv('REL','local'),utc=time.strftime('%FT%TZ',time.gmtime()),
     files={str(target.relative_to(ROOT)):h},slot=slot,panel=name,part=number,plan=plan_sha,packet=expected,
     guard=GUARD,axis=AXIS,drift=drift,clipped=clipped.tolist(),count=len(rows),elapsed=elapsed,
     source=card['approval']['source'],ids=residue(pools),ix=residue(select),rows=residue(rows),
     geometry=estimator.signature,scores=residue(answer),bytes=target.stat().st_size)
 atomic(journal,lambda f:f.write((json.dumps(data,indent=1,sort_keys=True,allow_nan=False)+'\n').encode()))
 log('COMMITTED alignment',name,number,len(rows),elapsed,'s',h)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--plan',required=True);p.add_argument('--probe',action='store_true');p.add_argument('--slot',type=int,default=SLOT)
 opt=p.parse_args();job(opt.plan,opt.slot,opt.probe)

