"""Unfamiliar opportunity in strict supported-locked orders."""
from joint_lineage_run18 import *
def diagnostic():
 voter,omit,ids,orders,q,info=enrolled('mixed',True)
 base,broad,early,first,solo,gate,p,s,ref=q;known=voter[4]
 meta,d=labels(True)
 k=pack_panel('offaxis','identity',meta,d,ids)
 roles=np.where(known[base],11,np.arange(1,11)[None,:]);earliest=roles.min(1)
 sources=dict(correct=base,broad=broad,first=first[:,:1],solo=solo[:,:1],nominees=np.c_[first[:,:2],solo[:,:2]],union=np.c_[base,broad,early,first,solo])
 print('name','A/W','pairs','slots','earliest budget','current',*list(sources)[1:])
 for i in k.active_targets:
  for sign in [1,0]:
   ix=k.ix[(k.t==i)&(k.y==sign)]
   if not len(ix):continue
   yes=earliest[ix]<=10
   if not yes.any():continue
   matches={name:(v[ix]==i).any(1)for name,v in sources.items()}
   print(k.acc[i],'A'if sign else'W',len(ix),yes.sum(),np.round((yes/earliest[ix]).sum(),1),matches['correct'].sum(),*[str((m&yes&~matches['correct']).sum())+'/'+str((m&~yes&~matches['correct']).sum())for name,m in list(matches.items())[1:]])
 print('distribution of role eligibility')
 for name in DEV:
  c=pack_panel(name,'identity',meta,d,ids)
  eligible=np.unique(c.ix)
  non=~known[base[eligible]]
  print(name,len(eligible),np.bincount(non.sum(1)),np.bincount(earliest[eligible]))
if __name__=='__main__':diagnostic()
