"""Smoke-test query-only direct and occupancy guard APIs, including singleton parity."""
from common_data import *
from fixed_roster import ExternalProtectedReceiver,ExternalRosterControl
import torch,gc
H=O/'presence'
def run(prefix,cls,subdir,policy,dev,inp):
 src=H/(prefix+'.npz')
 worker=cls(D/(prefix+'.npz'),BANK,src,policy=policy,device=dev)
 inp.extend([D/(prefix+'.npz'),D/(prefix+'.json'),src,src.with_suffix('.json')])
 rows=[]
 for name in COHORTS[prefix]:
  src=E/(name+'_features.npz');inp.append(src)
  data=read(src,'molecule')['molecule']
  ids=np.array([len(data)//3,len(data)-1,2,0,2])
  if subdir=='protected':
   file=H/subdir/name/(prefix+'_'+policy+'.npz')
   top=read(file,'top')['top'][ids]
  else:
   file=H/subdir/(name+'_order.npz')
   top=read(file,policy)[policy][ids]
  inp.append(file)
  baseline=O/'external'/name/(prefix+'_receiver.npz')
  old=read(baseline,'top')['top'][ids,:top.shape[1]];inp.append(baseline)
  p=worker.predict(data[ids],k=top.shape[1],batch=3)
  assert np.array_equal(p['top'],top), (prefix,name,policy,int((p['top']!=top).sum()))
  direct=worker.group[old]==2
  np.testing.assert_array_equal(p['protected'],direct)
  np.testing.assert_array_equal(old[direct],top[direct])
  if subdir=='roster':np.testing.assert_array_equal(p['roster_group'],worker.roster.group[old])
  assert np.array_equal(p['legacy'],worker.legacy[top]) and np.array_equal(top[2],top[-1])
  assert np.all(np.diff(p['allocation'],axis=1)<=0)
  assert np.array_equal(p['accession'],worker.acc[top])
  assert np.array_equal(p['support']>0,p['group']==2)
  singleton=worker.predict(data[ids[-1:]],k=10)
  assert np.array_equal(singleton['top'][0],top[-1,:10])
  gap=float(np.max(abs(singleton['score'][0]-p['score'][-1,:10])))
  assert gap<1.e-4,gap
  rows.append(dict(fit=prefix,api=cls.__name__,policy=policy,panel=name,positions=top.size,
     protected=int(direct.sum()),errors=0,singleton_score_gap=gap))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
 args=p.parse_args()
 if args.device=='cuda':
  torch.backends.cuda.matmul.allow_tf32=False
  torch.cuda.set_per_process_memory_fraction(min(.95,2.45*2**30/torch.cuda.get_device_properties(0).total_memory))
 rows=[];inp=[]
 for name in COHORTS:
  for cls,subdir,policy in [(ExternalProtectedReceiver,'protected','full_high_both'),(ExternalRosterControl,'roster','full_high')]:
   rows.extend(run(name,cls,subdir,policy,args.device,inp))
   print(name,policy,rows[-1]['errors'],flush=True);gc.collect()
 suffix='guard_checks_'+args.device
 out=O/(suffix+'.tsv')
 table(out,rows)
 final('full/phase17/'+suffix,[W/n for n in ('final_checks.py','receiver18.py','prior18.py','protected18.py','roster18.py','fixed_roster.py')],
    sorted(set(inp)),[out],errors=0,positions=sum(r['positions']for r in rows),checks=len(rows),
    singleton_max_score_gap=max(r['singleton_score_gap']for r in rows),device=args.device)
