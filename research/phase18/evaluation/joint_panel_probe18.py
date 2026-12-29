"""Small, local-only sanity checks for the library contribution comparison."""
from joint_panel_apply18 import *
from joint_panel_response18 import HEADS,direct_only
def main():
 a=load_direct(True)
 assert a.ids.shape==(47751,112)
 for mode in CONDITIONS:
  p,s,m=graph(a,mode);print(mode,len(p),int((s>.33).sum()),m,flush=True)
 library()
 import lightgbm as lgb
 from joint_panel_fit18 import columns
 voting=Response.__new__(Response);voting.nthreads=1;voting.boosters={}
 subset=np.r_[0:96,1500:1600,17000:17100,25000:25100]
 b=pack(a.ids[subset],a.features[subset],ep.LABELS)
 rng=np.random.default_rng(18110)
 p=np.stack([rng.choice(len(subset),12,replace=False)for _ in subset])
 z=rng.random(p.shape,dtype='f')
 idx=np.arange(len(subset))
 c,x=ep.assemble(b,idx[:85],p[:85],z[:85])
 for k in HEADS:
  mask=columns(c,k);f=x[:,:,mask].reshape(-1,int(mask.sum()))
  u=lgb.Dataset(f,label=rng.integers(2,size=len(f)),feature_name=np.asarray(c)[mask].tolist())
  voting.boosters[k]=lgb.train(dict(objective='binary',num_threads=1,verbosity=-1),u,num_boost_round=3)
 y,w=voting.predict(b,p,z,batch=73)
 r,_=voting.predict(b,np.full_like(p,-1),z,batch=87)
 np.testing.assert_array_equal(r['self'],y['self'])
 assert np.count_nonzero(r['joint']!=y['joint'])>0
 length=ep.N
 known=np.zeros(length,bool);known[np.unique(a.ids)]=True
 def make(j):return rng.choice(np.flatnonzero(~known),10,replace=False)
 full=np.stack([make(v)for v in subset]);full[:,1::2]=a.ids[subset,:5]
 for key in y:
  for k in (0,1,3,10):
   out=direct_only(full,known,y[key],k)
   np.testing.assert_array_equal(out[:,0::2],full[:,0::2])
   assert (np.diff(np.sort(out,axis=1),axis=1)>0).all()
   assert (out[:,1:2*k:2]==full[:,1:2*k:2]).all()
 print('validated',len(subset),len(y),'direct/peer synthetic, full and independent reorderings')
if __name__=='__main__':main()
