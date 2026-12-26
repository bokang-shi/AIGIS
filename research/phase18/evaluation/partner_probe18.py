"""Profile controlled prot0-only placement before transporting to family1."""
from partner_stack18 import *
from partner_rules18 import transaction
def assess(name):
 assert name=='prot0'
 s,ctrl,d,obj,info=query(name,True)
 obs=observations(s)
 lines=[]
 def add(method,arm,ordering):
  for key,x in ordering.items():
   r=metrics0(s,x,obs)
   lines.append(dict(method=method,base=arm,rule=key,**r))
 add('reference','input',ctrl)
 for method in ('dominant','historical','untrained','popular','support'):
  b,w=extract(s,d,obj,info,method)
  r,h=extract(s,d,obj,info,method,first=True)
  for source in ('corrected','depth_four'):
   trials={}
   for j in range(0,s.n,1024):
    q=slice(j,j+1024)
    pol=transaction(ctrl[source][q],s.direct,d['u'][q],d['c'][q],b[q],w[q],r[q])
    if not trials:trials={k:np.empty((s.n,10),'i2')for k in pol}
    for k,v in pol.items():trials[k][q]=v
   add(method,source,trials)
   marker(source,method)
   del trials;gc.collect()
  if method=='dominant':
   frame=pd.DataFrame(lines)
   print(frame.nlargest(10,'map10').round(6).to_string(index=False))
 path=OUT/name/'opportunities.tsv';tsv(path,lines)
 sm.dump(path.with_suffix('.json'),dict(source=info,selection=sm.sha(path),code={k:sm.sha(H/k)for k in
   ('partner_probe18.py','partner_stack18.py','partner_rules18.py','rank_depth_screen18.py')}))
 df=pd.DataFrame(lines)
 print('best scores')
 print(df.nlargest(12,'map10').round(6).to_string(index=False))
 print('best responses')
 print(df.nlargest(8,'A').round(6).to_string(index=False))
if __name__=='__main__':assess('prot0')
