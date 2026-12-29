"""Optional Independent Prediction alternatives using historical nomination counts.

No cohort, labels, membership information, or inter-molecule relations are
inputs. Names of the score fields follow the screened prediction service.
The corresponding development intervention uses the recorded post-2023
application filter. Neither fitting nor disk access occurs in this module.
"""
import numpy as np

AXIS_SHA='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
HISTORY_SHA='61d5ab3a45660bd8fd17b13b8808de6b9bb761d5b24bea791616c634fed9bd44'
RULES=('weighted_rapid','weighted_all','weighted_sign','weighted_equal')

def _check(condition,name):
 if not condition:raise ValueError(name)

def first(x,k=10):
 """Take the first k valid, distinct candidates with stable tie handling."""
 out=np.empty((len(x),k),'i4')
 for start in range(0,len(x),768):
  z=x[start:start+768]
  ok=(z>=0)&~np.tril(z[:,:,None]==z[:,None,:],-1).any(2)
  if not np.all(ok.sum(1)>=k):raise ValueError('Too few distinct candidates')
  out[start:start+len(z)]=z[ok&(ok.cumsum(1)<=k)].reshape(len(z),k)
 return out

def offer(z,allow):return np.where(allow[:,None],z,-1)
def rankof(ids,keys):
 a=(ids[:,:,None]==keys[:,None,:])
 return np.where(a.any(2),a.argmax(2)+1,100).astype('f')
def evidence(seq,keys,v,default=.0):
 eq=(seq[:,:,None]==keys[:,None,:])
 return np.where(eq.any(2),np.take_along_axis(v,eq.argmax(2),1),default)

def _supported(known,p,chem,sharp,ids,v,u,c):
 pool=np.column_stack((chem,np.where(known[p],p,-1),u,sharp))
 hist=np.where(v[:,:,0]>0,ids,-2)
 local=evidence(pool,hist,.40*v[:,:,4]+.40*v[:,:,5]+.20*v[:,:,6],.5)
 potency=evidence(pool,hist,v[:,:,10],0.)
 report=evidence(pool,u,c[:,:,0],0.)
 sign=evidence(pool,u,c[:,:,1],.5)
 veto=(local<.22)&(sign<.52)
 r=rankof(pool,chem)
 base=(r<100)*r**(-.6)
 spare=np.where(r<100,.0,.08*sign+.06*local+.07*potency+.04*report)
 merit=np.where(pool>=0,2.+base+spare-1.5*(veto&(r>1)),-50.)
 order=np.argsort(-merit,axis=1,kind='stable')
 return first(np.take_along_axis(pool,order,axis=1))

def _rank(bank,a,key):
 r=np.arange(1.,13.)[None,:]
 pop=bank[key][a]
 position=bank[key+'_rr'][a]
 support=.6*np.log1p(pop)+.4*np.log1p(2.*position)
 score=-np.log(r+.3)+3*.43*support
 if key=='cover_standard':score+=4.*bank['observed'][a]
 ids=np.take_along_axis(a,np.argsort(-score,axis=1,kind='stable'),1)
 if key=='site':return ids
 # The projection contributes historically covered receptors. All other
 # paths, including site, are still open to unannotated proteins.
 admit=bank['observed'][ids]
 pos=np.argsort(~admit,axis=1,kind='stable')
 return np.take_along_axis(np.where(admit,ids,-1),pos,1)

def _block(bank,known,p,chem,sharp,ids,v,union,c,site,projected,empirical,r,gap):
 body=_supported(known,p,chem,sharp,ids,v,union[:,0],c[:,0])
 confirm=(site==empirical).any(1)
 verify=(projected==empirical).any(1)
 a=_rank(bank,site,'site')
 b=_rank(bank,projected,'cover_standard')
 d,t=(.5*c[:,:,:,0]*c[:,:,:,1]+.5*c[:,:,:,2]).max(2).T
 close=v[:,0,13];dense=v[:,0,15];size=v[:,0,3]
 broad=(d<.15)&(close<.50)&(dense<.52)
 sparse=(d<.12)&(dense<.46)&(size<1.34)
 scarce=(d<.06)&(dense<.37)&(size<1.28)
 moderate=~((d>=.18)|(dense>.72))
 eligible=(d<.15)&((close<.44)|(size<1.15))
 contact=confirm&(r>.62)&(gap>.44)
 empirical_ok=((gap>1.1)&(r>.72)&(close<.62))|contact|(confirm&verify)
 backup=(d<.20)&(gap>.40)&(verify|confirm)&(r>.60)
 teacher=(~known[p[:,0]])&(t>.012)&(r<.76)&(close<.62)
 early=(d<.075)&(gap<.6)&(r>.6)&(chem[:,0]!=sharp[:,0])&sparse
 orders={}
 for rule in RULES:
  more=rule in ('weighted_rapid','weighted_all')
  strict=rule=='weighted_sign'
  lead=(contact|(confirm&verify))&(d<.15)if strict else empirical_ok&(d<.17)
  second=teacher&(r>.28)if strict else teacher
  first_a=scarce&(gap<.9)&(r>=.65)if rule=='weighted_rapid'else early
  depth=moderate if more else broad
  tail=broad if more else eligible
  orders[rule]=first(np.column_stack([
    offer(empirical,lead),offer(p[:,:1],second),offer(a[:,:1],first_a),
    body[:,:1],offer(empirical,backup&bool(not strict)),
    offer(a[:,:1],broad if more else sparse),offer(b[:,:1],sparse if more else scarce),
    body[:,1:2],offer(a[:,:2],depth),offer(b[:,:2],depth),
    body[:,2:3],offer(a[:,2:4],tail),offer(b[:,2:3],tail),
    body[:,3:4],offer(a[:,4:7],broad),offer(b[:,3:4],broad),body]))
 return orders

def weighted(background,rank_priority,active_known,chemical_combined,chemical_sharp,chem_ids,chem_features,
             union_ids,c,site,projected,empirical,relative,margin):
 """Rank four alternatives for n independent molecules.

 background is the preloaded rank_weighted.npz dictionary, shared by all
 queries. active_known is the Boolean direct-support vector. site and
 projected are unsupported top-12 lists. empirical is the best unsupported
 template ID or an ordered matrix with that ID in the first column.
 relative and margin are distinct_relative and distinct_margin, computed
 from the original unrounded structural template outputs.
 """
 known=np.asarray(active_known)
 p,chem,sharp,ids,u,s,r,e=map(np.asarray,(rank_priority,chemical_combined,chemical_sharp,
                                             chem_ids,union_ids,site,projected,empirical))
 _check(p.ndim==2 and len(p)>0,'Expected a nonempty batch')
 n=len(p)
 if e.ndim==1:e=e[:,None]
 _check(e.ndim==2 and len(e)==n and e.shape[1]>=1,'Template layout')
 e=e[:,:1]
 v=np.asarray(chem_features,dtype='f')
 c=np.asarray(c,dtype='f')
 rel=np.asarray(relative,dtype='f').reshape(-1)
 gap=np.asarray(margin,dtype='f').reshape(-1)
 _check(known.shape==(20429,) and known.dtype==bool,'Support mask')
 _check(str(background['axis_sha256'])==AXIS_SHA and str(background['source'])==HISTORY_SHA,'Incorrect reference')
 _check(np.array_equal(known,background['known']),'Expected screened common bank')
 _check(p.shape==chem.shape==sharp.shape==(n,10)and ids.shape==(n,24)and v.shape==(n,24,18)
      and u.shape==(n,2,12)and c.shape==(n,2,12,3)and s.shape==r.shape==(n,12)
      and rel.shape==gap.shape==(n,),'Incorrect ranking layout')
 for z in (p,chem,sharp,u,s,r,e,ids[v[:,:,0]>0]):
  _check(z.dtype.kind in 'iu'and z.size and z.min()>=0 and z.max()<20429,'Invalid protein index')
 for z in (p,chem,sharp,s,r,u.reshape(n,24)):
  _check((np.diff(np.sort(z.astype('i4'),axis=1),axis=1)>0).all(),'Duplicate input rank')
 for z in (v,c,rel,gap):_check(np.isfinite(z).all(),'Nonfinite input')
 _check((c>=0).all()and(c<=1).all()and(rel>=0).all()and(rel<=1.001).all(),'Input values')
 _check(known[chem].all()and known[sharp].all()and known[u[:,0]].all(),'Expected supported nominees')
 for z in (u[:,1],e,s,r):_check(not known[z].any(),'Expected unsupported nominees')
 out={k:np.empty((n,10),'i4')for k in RULES}
 for i in range(0,n,1024):
  q=slice(i,i+1024)
  block=_block(background,known,*(z[q]for z in (p,chem,sharp,ids,v,u,c,s,r,e,rel,gap)))
  for key,order in block.items():out[key][q]=order
 return out
