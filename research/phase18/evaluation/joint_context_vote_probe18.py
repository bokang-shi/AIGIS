from joint_context_probe18 import *
from joint_lineage_run18 import enrolled
from joint_lineage18 import history as family,predict as allocate0
from joint_context_vote18 import *
def pilot():
 mode='mixed'
 voter,omit,ix,base,q,info=enrolled(mode,True)
 role=voter[4]
 args=material()
 t=args[-1]
 a=family(*voter,control='exact',exclude=omit)
 held={k:v[t]for k,v in base.items()}
 active=((args[2]>=0)&(args[3]>.33)).any(1)
 for k,v in allocate0(a,*(h[t]for h in q)).items():held['exact_'+k]=v
 x,g=predict(*args[:-1])
 held['first']=q[3][t]
 outputs=place(role,held,x,g,active)
 print('registered',hashlib.sha256(str({k:stamp(v)for k,v in outputs.items()}).encode()).hexdigest(),flush=True)
 m,y=labels(True)
 d=pack_panel('offaxis','identity',m,y,t);b=pack_panel('offaxis','no_leader',m,y,t)
 ref={k:held[k]for k in ('correct','broad','exact_rank','exact_visible','exact_preserve')}
 for k,v in {**ref,**outputs}.items():
  a=accuracy(d,v);c=accuracy(b,v)
  z=a.measures
  print('%17s'%k,'%.5f %.5f'%(z['map10'],c.measures['map10']),*[z[h]for h in ('A','W','targets','A1','W1')])
if __name__=='__main__':pilot()
