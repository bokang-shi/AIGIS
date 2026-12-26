from partner_scale18 import *
from score18 import _pair_rank,_query_metrics
from partner_adapt18 import suggest
OPTIONS=('one_hard_balanced','one_soft_balanced','raw_hard_historical','one_soft_historical','bio_soft_balanced')

def profile_admission():
 s,ctrl,g,obj,info=query('prot0',True)
 o=observations(s);choices=candidate_study(obj,g['driver'],s.name)
 axis=sm.read(REG/'full/axis.npz','acc')['acc']
 w=level(s.n,s.q[(s.y==1)&(axis[s.t]=='P03951')])==0
 active=level(s.n,s.q[s.y==1])>0
 keep=w&active
 lines=[]
 def record(base,orders,opt):
  origin=ctrl[base]
  hit0=_pair_rank(origin,s.q,s.t)
  prev=_query_metrics(s.n,s.q,s.y,hit0)
  positive=(s.y==1);scope=positive&(axis[s.t]=='P03951')
  for key,y in orders.items():
   mark=_pair_rank(y,s.q,s.t)
   q=_query_metrics(s.n,s.q,s.y,mark)
   diff=q['map10_all']-prev['map10_all']
   delta=(mark>0).astype(int)-(hit0>0)
   x=metrics0(s,y,o)
   lines.append(dict(base=base,model=opt,policy=key,effect=diff[active].mean(),sensitivity=diff[keep].mean(),
    dominant=int(delta[scope].sum()),other=int(delta[positive&~scope].sum()),changed=count((y!=origin).any(1)),**x))
 for arm in OPTIONS:
  plan=choices[arm][g['driver']]
  for k in ('corrected','depth_four'):
   options={}
   for j in range(0,s.n,1024):
    a=slice(j,j+1024)
    z=suggest(ctrl[k][a],s.direct,g['u'][a],g['c'][a],plan[a],g['ids'][a],g['v'][a])
    if not options:options={q:np.empty((s.n,10),'i2')for q in z}
    for q,v in z.items():options[q][a]=v
   record(k,options,arm)
   marker(k,arm)
   del options;gc.collect()
 df=pd.DataFrame(lines)
 path=OUT/s.name/'placement.tsv';tsv(path,lines)
 sm.dump(path.with_suffix('.json'),dict(source=info,results=sm.sha(path),code={k:sm.sha(H/k)for k in
    ('partner_adapt_test18.py','partner_adapt18.py','partner_scale18.py','partner_stack18.py')}))
 show='base model policy map10 A W DA TA dual first dominant other sensitivity'.split()
 for k in ('map10','sensitivity','A'):
  print(df.nlargest(8,k)[show].round(6).to_string(index=False))
if __name__=='__main__':profile_admission()
