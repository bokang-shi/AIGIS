"""Reconcile changed evidence in one ten-slot order. No labels and no other molecules."""
import numpy as np
def preserve(prior,current,hold,ordered=True):
 assert prior.shape==current.shape==hold.shape and hold.dtype==bool and prior.shape[1]==10
 assert np.all(np.diff(np.sort(current,1),axis=1)>0) and np.all(np.diff(np.sort(prior,1),axis=1)>0)
 fixed=(current[:,:,None]==prior[:,None,:])&hold[:,None,:]
 eligible=~fixed.any(2)
 capacity=10-hold.sum(1)
 assert (eligible.sum(1)>=capacity).all()
 use=eligible&(eligible.cumsum(1)<=capacity[:,None])
 result=prior.copy();result[~hold]=current[use]
 if not ordered:
  hit=result[:,:,None]==current[:,None,:]
  rank=np.where(hit.any(2),np.argmax(hit,2),10+np.arange(10))
  result=np.take_along_axis(result,np.argsort(rank,axis=1,kind='stable'),1)
 if ordered:assert np.array_equal(result[hold],prior[hold])
 assert np.all(np.diff(np.sort(result,1),axis=1)>0)
 assert np.all(((result[:,None,:]==prior[:,:,None]).any(2))|~hold)
 return result
def rules(prior,current,known,seen):
 candidate=~known[prior];absent=~seen[prior]
 cold=candidate&absent
 f=lambda gate:preserve(prior,current,gate)
 return dict(hold_cold=f(cold),keep_cold=preserve(prior,current,cold,False),hold_first=f(cold&(cold.cumsum(1)==1)),
   hold_five=f(cold&(np.arange(10)<5)),hold_role=f(candidate),hold_unchanged=f(absent))
def deliver(prior,current,known,seen):
 out=rules(prior,current,known,seen)
 a=np.array([1,3,len(prior)-1,0,2,1])
 for k,r in rules(prior[a],current[a],known,seen).items():assert np.array_equal(out[k][a],r)
 cold=~known[prior]&~seen[prior]
 assert np.array_equal(out['hold_cold'][cold],prior[cold])
 assert np.array_equal(np.sort(out['hold_cold'],1),np.sort(out['keep_cold'],1))
 return out
if __name__=='__main__':
 from paths18 import *
 HOME=Path(__file__).resolve().parent;sys.path.insert(0,str(HOME.parent/'renewal'))
 import roster18 as u
 assert SCOPE=='publication'
 tag='rolling_reserve'
 files=[];sources={}
 for day in ('2017_12','2019_11','2021_04'):
  dep='rolling_lock_'+day
  verified(dep);sources[dep]=sha(J/(dep+'.json'))
  f=O/'rolling'/day/'issued.npz';v=read(f,'reference','challenger','known','seen','test')
  out=deliver(v['reference'],v['challenger'],v['known'],v['seen'])
  p=f.with_name('preserved.npz');u.compressed(p,test=v['test'],**out);files.append(p)
 for name in ('history','predictions','follow'):
  u.expect(name);sources[name]=sha(u.mark(name))
 z=read(u.ROOT/'update.npz','known','targets');seen=np.zeros(20429,bool);seen[z['targets']]=True
 x=read(u.ROOT/'orders.npz','row','reference')
 y=read(u.ROOT/'shield.npz','row','challenger')
 assert np.array_equal(x['row'],y['row'])
 out=deliver(x['reference'],y['challenger'],z['known'],seen)
 p=O/'rolling/2023_05/preserved.npz';u.compressed(p,row=x['row'],**out);files.append(p)
 done(tag,files,sources=sources,code=sha(Path(__file__)),plan=sha(HOME/'PROTECTION.md'))
