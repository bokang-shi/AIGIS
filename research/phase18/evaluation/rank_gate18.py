"""Predeclared independent gates between full-candidate and role-specific orders.

No identity, endpoint, panel metadata or outcomes are inputs. Chemistry can
retain or prioritize the known roles. It does not erase the unsupported
contest. All candidates enter through a fixed two-role ranking.
"""
import numpy as np

def select(mask,a,b):
 return np.where(mask[:,None],a,b)

def direct_reorder(order,chemical,direct,max_head=0):
 m=direct[order];match=(chemical[:,:,None]==order[:,None,:])
 locked=m&(m.cumsum(1)<=max_head)
 accepted=~(match&locked[:,None,:]).any(2)
 r=order.copy();unknown=m&~locked
 take=accepted&(accepted.cumsum(1)<=unknown.sum(1,keepdims=True))
 r[unknown]=chemical[take]
 assert np.array_equal(direct[r],m)
 return r

def calibrate(teacher,base,chemical,sharp,nearest,union,known):
 ids,heads=union
 assert np.array_equal(known[ids],np.broadcast_to(np.array([[True],[False]]),ids.shape))
 n=len(base)
 assert nearest.shape==(n,) and known[chemical].all() and known[sharp].all()
 a,b,c=np.moveaxis(heads.astype('f'),3,0)
 score=.8*a*b+.2*c
 direct,transfer=score.max(2).T
 top=ids[np.arange(n),0,score[:,0].argmax(1)]
 # Two independent chemical rankings plus the fitted head.
 consensus=(chemical[:,0]==sharp[:,0])
 covered=(chemical[:,:3]==top[:,None]).any(1)
 allied=(transfer>.025)&(direct>.045)
 preferred=(transfer>direct*.31)|(transfer>.075)
 trusted=(direct>=.15)&(transfer<.022)
 close=nearest>=.5
 # Evidence for choice includes direct chemistry, but transfer support
 # can preserve the wider candidate competition at high novelty.
 favorable=(consensus|covered)&(close|trusted)&~preferred
 broad=((direct>.065)|(nearest>.43))&~preferred
 candidate=(direct>.02)&(transfer<=.018)
 stable=~preferred&~allied
 weak=(direct<.04)&(transfer<.012)
 unit=teacher['coupled']
 agreement=(known[unit[:,0]]==known[base[:,0]])
 both_transfer=(~known[unit[:,0]])&(~known[base[:,0]])
 confident=teacher['consistent']
 fixed=teacher['response'];chem=teacher['chemistry']
 hold=select(both_transfer,confident,unit)
 # The conditional choice preserves high-confidence transfer objects.
 backup=select((~agreement|weak)&~allied,fixed,hold)
 # Replace supported positions only where chemical order is favored.
 out={}
 out['precision']=select(favorable,chem,unit)
 out['agreement']=select(favorable,chem,backup)
 out['retention']=select(broad,chem,backup)
 out['consensus']=select(broad&consensus,chem,select(stable,fixed,unit))
 out['supported']=select(candidate|favorable,chem,select(stable,fixed,unit))
 out['mixture']=select(trusted|favorable,chem,select(stable,fixed,confident))
 out['complement']=select(stable,chem,hold)
 out['reserve']=select(allied,unit,select(broad,chem,fixed))
 out['confidence']=select(stable,teacher['sharp'],unit)
 out['direct_order']=select(favorable|broad,direct_reorder(unit,chemical,known),backup)
 out['protect']=select(stable,direct_reorder(unit,chemical,known,1),unit)
 out['recognize']=select((~known[base[:,0]])&~allied,fixed,select(broad,chem,unit))
 for k,x in out.items():
  assert x.shape==(n,10) and x.min()>=0 and x.max()<len(known) and (np.diff(np.sort(x,axis=1),axis=1)>0).all()
 return out,dict(allied=allied,preferred=preferred,trusted=trusted,close=close,stable=stable,
   candidate=candidate,broad=broad,favorable=favorable,weak=weak)

