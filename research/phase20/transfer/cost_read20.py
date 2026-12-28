"""Apply the unchanged dense issue/review protocol to the independent anchored release."""
import response_cost20 as test
import dense_issue20 as issuer
import cost_review20 as audit
import sys,numpy as np
from threadpoolctl import threadpool_limits
import torch
def bind():
 # Each production of results runs in a clean process on a distinct directory.
 assert test.SHELF!=issuer.SHELF and test.WEIGHT!=issuer.WEIGHT
 for module in (issuer,audit):
  for name in ('PLAN','SEEDS','SHELF','WEIGHT','path','stamp','EPOCHS'):setattr(module,name,getattr(test,name))
  module.PACKS=test.SEEDS
 audit.ROOT=test.SHELF/'report'
def extra():
 stamp=test.io.sha(test.SHELF/'issuance.json')
 z,m,orders,nominees,traces=audit.released()
 report=audit.report;report.z=z
 relevant=['chemical','full','permuted','sham','global','segments','alternative','positive','positive_graph']
 report.studies={k:audit.grade.score(z,v)for k,v in orders.items()if k.split('__')[0]in relevant}
 cases=[]
 for other in ['chemical','sham','global','alternative','positive']:
  cases.append(('segments',other,False))
  for seed in test.SEEDS:cases.append((f'segments__{seed}',f'{other}__{seed}',False))
 pairs=[report.effect(*item)for item in cases]
 f=test.SHELF/'region';f.mkdir(exist_ok=True,parents=True)
 report.table(f/'paired.tsv',pairs)
 ac=~z.veto[z.q]&z.y;wk=~z.veto[z.q]&~z.y
 def signed():
  a=report.studies['full']
  for ref in ['permuted','sham','chemical','global','positive']:
   b=report.studies[ref]
   for sign,active in [('active',ac),('weak',wk)]:
    for mask,name in [(z.history<=100,'low'),((z.history>100)&(z.history<=500),'middle'),(z.history>500,'high'),
                      (np.ones(len(ac),bool),'all')]:
     take=active&mask;groups=z.group[z.q[take]]
     delt=(a.hit.astype('i4')-b.hit)[take]
     value=audit.grade.interval(groups,delt)
     target=z.t[take];t,rev=np.unique(target,return_inverse=True)
     gain=np.bincount(rev.ravel(),weights=delt)
     n=len(delt)
     yield dict(method='full',ref=ref,sign=sign,stratum=name,n=n,groups=len(np.unique(groups)),
       change=int(delt.sum()),plus=int((delt>0).sum()),minus=int((delt<0).sum()),
       lower_count=value['lo']*n,upper_count=value['hi']*n,targets=len(t),positive_targets=int((gain>0).sum()),
       gain_outside_best=delt.sum()-gain.max(),negative_targets=int((gain<0).sum()))
 report.table(f/'targets.tsv',list(signed()))
 test.io.note(f/'inputs.json',dict(issues=stamp,paired=test.io.sha(audit.ROOT/'signed.json'),code=test.io.sha(__file__)))
 test.io.say('EXTRA',test.io.note(f/'signed.json',{p.name:test.io.sha(p)for p in f.iterdir()if p.name!='signed.json'}))
if __name__=='__main__':
 torch.set_num_threads(1);bind()
 with threadpool_limits(1):
  if sys.argv[2]=='seal':issuer.main()
  elif sys.argv[2]=='review':
   audit.assess();extra()
  else:raise ValueError('Unsupported action')
