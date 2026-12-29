"""Regression probes on the signed raw 75-case fixture, no evaluation packet."""
import joint_neighborhood_control18 as n
import joint_fixed_vote18 as control
import joint_fixed_rank18 as worker
import numpy as np
from joint_scope_inputs18 import HERE,sha,text,digest
NAMES=('agreement','broad_spare')
def verified(s,prior,ids,ext=None):
 batch=n.prepare(s.service,s.x,ids)
 fixed=n.prepare(s.service,s.x,ext)if ext is not None else None
 raw=s.service.analyze(batch,reference=fixed)
 initial={k:v.copy()for k,v in raw[1].items()}
 trace=raw[2]
 if ext is not None:
  ix=np.r_[ids,ext]
  refs,_,_=n.canonical(*fixed['entries'][1:])
  ctx=dict(peers=np.where(trace['peers']>=0,trace['peers']+len(ids),-1),weights=trace['weights'],
    origin=np.arange(len(ids)),reps=refs+len(ids),group=None,shared=s.shared[ix],standard=s.standard[ix])
 output={}
 for opt in control.OPTIONS:
  decision=control.refocus(s.service,raw,prior,reference=fixed,option=opt)
  if ext is None:
   test=n.delivery(s,batch,decision,ids,np.arange(len(ids)))
  else:
   test={}
   for k in NAMES:
    base=decision[1][k]
    ordered=n.rare.predict(base,~s.service.known,s.factors,s.shared[ids],s.standard[ids],s.prior,origin=ids,context=ctx)
    test[k]=dict(base=base,final=ordered['peers_deadline'])
  for k in NAMES:
   served=s.service.deliver(decision,strategy=k)
   actual=np.asarray([[s.service.direct.inverse[v]for v in r['order']]for r in served])
   np.testing.assert_array_equal(actual,test[k]['base'])
   output.update({opt+'_'+k+'_'+stage:a.copy()for stage,a in test[k].items()})
 for k,v in initial.items():np.testing.assert_array_equal(v,raw[1][k])
 return output
def main():
 s=n.state();prior,h=worker.prior(s.service.known,True)
 def subjects(items):return np.asarray([s.lookup.index(x['query_id'])for x in items])
 focal=subjects(n.jsonread(n.SUB)['results'])
 whole=subjects(n.jsonread(n.WHOLE)['broad_spare_peers_deadline'])
 reps,alias,_=n.canonical(s.x['fp'],*s.x['keys'].T)
 bits=np.unpackbits(s.x['fp'][:,0],axis=1).astype('f')
 both=bits@bits[focal].T
 score=both/(bits.sum(1)[:,None]+bits[focal].sum(1)[None]-both).clip(1)
 other=reps[score[reps].max(1)<=.33]
 assert len(other)==59
 first=verified(s,prior,focal)
 ids=np.arange(len(focal))
 external=verified(s,prior,focal[:3],focal[3:])
 counts={}
 def check(tag,reference,expected,actual,j):
  total=0
  for k in reference:
   np.testing.assert_array_equal(reference[k][expected],actual[k][j])
   total+=reference[k][expected].size
  counts[tag]=total
 check('gallery',first,ids,verified(s,prior,whole),[whole.tolist().index(i)for i in focal])
 for num in (1,8,25,59):
  check('add_'+str(num),first,ids,verified(s,prior,np.r_[focal,other[:num]]),ids)
 for k,seq in [('reverse',ids[::-1]),('duplicates',np.r_[ids,0,5,0,2])]:
  check('common_'+k,first,seq,verified(s,prior,focal[seq]),np.arange(len(seq)))
 for k,seq in [('reverse',[2,1,0]),('duplicates',[0,2,0,1]),('singleton',[1])]:
  check('reference_'+k,external,seq,verified(s,prior,focal[seq],focal[3:]),np.arange(len(seq)))
 check('external_additions',external,np.arange(3),verified(s,prior,focal[:3],np.r_[focal[3:],other]),np.arange(3))
 note=dict(prior=h,dilution=sha(HERE/'joint_dilution.json'),script=sha(HERE/'joint_fixed_check18.py'),
   api=sha(HERE/'joint_fixed_vote18.py'),probe={k:digest(v.astype('i4'))for k,v in first.items()},validated=counts)
 text(HERE/'joint_fixed_check.json',note)
 print(sum(counts.values()),'validated positions',sha(HERE/'joint_fixed_check.json'))
if __name__=='__main__':main()
