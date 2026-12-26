"""Characterize the unlabelled cross-role signal before the external stress tests."""
from joint_panel_diagnose18 import *
def bands():
 args,index,orders=inputs0()
 sure,early,known,a,b,peers,sim=args
 meta,y=labels(True)
 rosters={k:pack_panel(k,'identity',meta,y,index)for k in DEV}
 for k,v in (('credit',a['joint_gate'][:,3]),('sign',a['joint_gate'][:,4]),('gap',a['joint_gate'][:,1]),('tgap',b['distinct_gate'][:,1])):
  print(k,[(r,np.round(np.percentile(v[np.unique(d.ix)],[5,10,25,50,75,90,95]),3))for r,d in rosters.items()])
 credit=a['joint_gate'][:,3];top=a['joint'][:,0]
 m=known[early[:,0]]
 for name,d in rosters.items():
  v=d.ix[d.y==1];labels0=d.t[d.y==1]
  z=np.column_stack([np.any(order[v]==labels0[:,None],axis=1)for order in (sure,early,a['joint'],b['original'],b['solo'])])
  hit=np.column_stack([order[v,0]==labels0 for order in (sure,early,a['joint'],b['original'],b['solo'])])
  for recent in (True,False):
   edges=np.r_[-100.,-3.,-1.8,-.85,0.,1.1,100.]
   for i in range(len(edges)-1):
    j=(m[v]==recent)&(credit[v]>edges[i])&(credit[v]<=edges[i+1])
    if j.sum()>0:print(name,recent,edges[i],j.sum(),'any',*z[j].sum(0),'lead',*hit[j].sum(0))
if __name__=='__main__':bands()
