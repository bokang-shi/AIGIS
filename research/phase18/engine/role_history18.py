"""Assay-role counterfactuals on the historical, publication-purged register.

The bank is assigned one of four pseudo-cold partitions per historical query,
independently of every response. One experiment uses protein-level withholding,
the other keeps sequence-neighbour groups together. Direct evidence is built
only from remaining receptors after removing the query paper and chemistry.
"""
from episodes18 import *
from scipy import sparse
import os,sys
DONORS='d4430198dee050ac2d24c38f9fe03660fde6aee7c6c2bf5a2226dcda5d506b35'
INTERVALS='5a568bfb6531830ce702af93dd0a10007831d1905c128385f6e5add3dabc02d4'
N=20429
SEED_ROLE=861113
N_DIRECT=20;PREFIX=48
def archive():
 r=PRIVATE/'publication';j=r/'journal/episodes_donors.json'
 assert sha(j)==DONORS
 record=load(j);files={k.replace(chr(92),'/'):h for k,h in record['files'].items()}
 root=r/'results/episodes/donors'
 def checked(f,*columns):
  assert sha(f)==files[f.relative_to(PRIVATE).as_posix()]
  return read(f,*columns)
 d=checked(root/'reference.npz','index','origin','doc')
 assert np.array_equal(d['index'],history()['index'])
 return d,root,checked
def setup_roles():
 d,_,_=archive()
 h=history();obs=active_bank();z=axis()
 # A sequence is an atomic unit, even for one-to-one mappings here.
 cluster=z['seq_group'].astype('i4');cg,inv=np.unique(cluster[obs],return_inverse=True)
 rng=np.random.default_rng(SEED_ROLE);role=np.full(N,-1,dtype='i4')
 role[obs]=(rng.permutation(len(cg))%4)[inv.ravel()]
 # Independent public-study allocation. No target or sign determines the split.
 query=d['origin'];doc=d['doc'][query]
 _,j=np.unique(doc,return_inverse=True)
 fold=rng.permutation(int(j.max())+1)[j.ravel()].astype('i4')%4
 role_mask=np.array([obs&(role!=k)for k in range(4)]+[obs])
 assert np.all(role_mask[:4].sum(0)[obs]==3)
 assert not np.any(role_mask[:,~obs])
 for m in role_mask[:4]:assert not np.isin(cluster[obs&~m],cluster[m]).any()
 keep=np.zeros((5,len(h['index'])),dtype=bool)
 for i,v in enumerate(role_mask):keep[i,h['x'][v[h['target']]]]=True
 assert keep[4].all()
 return dict(bank=role_mask,fold=fold,keep=keep,origin=query)
def clean_history():
 h=history();z=signed_array(I/'evaluation/assay_intervals.npz',INTERVALS,['row17','continuous_ok','exact','i','t','y','px','doc'])
 u=np.full(int(z['row17'].max())+1,-1,'i4');u[h['events']]=np.arange(len(h['x']))
 i=u[z['row17']];legal=(i>=0)&z['continuous_ok']&z['exact']
 j=i[legal]
 assert np.array_equal(h['index'][h['x'][j]],z['i'][legal])
 assert np.array_equal(h['doc'][j],z['doc'][legal]) and np.array_equal(h['raw'][j],z['y'][legal])
 assert np.array_equal(h['target'][j],axis()['legacy_to_row'][z['t'][legal]])
 n=len(h['x']);cnt=np.bincount(j,minlength=n);mid=np.bincount(j,weights=z['px'][legal],minlength=n)/cnt.clip(min=1)
 correct=np.where(cnt>0,mid,np.nan).astype('f')
 stamp('exact potency',int((cnt>0).sum()),'versus',np.isfinite(h['px']).sum(),'prior finite without exact',np.sum((cnt==0)&np.isfinite(h['px'])))
 return dict(h,px=correct)
def batches(arm='training'):
 h=history()
 if arm=='training':
  r,root,checked=archive()
  for j in range(0,len(r['origin']),4096):
   z=checked(root/f'h{j:06d}.npz','index','sim','focus','origin')
   assert np.array_equal(r['origin'][j:j+len(z['origin'])],z['origin'])
   yield j,z
 else:
  assert arm in PANELS_LATE
  refs={'supported_late':'51bbc513a3b8423eb71e65a5cdaaedd1acd4dc03d96537e2539a7db702f3f3d0','offaxis':'a3bc15d7dbe589349f44f72203b591a8694ddde2c6451465cf74dacc24b8a310'}
  root=PRIVATE/'publication/results/ligands'/arm
  for j in range(0,PANELS_LATE[arm][1],4096):
   d=read(root/f'b{j:06d}.npz','ref','index','sim','views');assert str(d['ref'])==refs[arm]
   v=d['views'][:,0,:128].astype('f');index=d['index'][:,0,:128]
   yield j,dict(origin=np.arange(len(v),dtype='i4')+j,index=index,
    sim=d['sim'][:,0,:128].astype('f2'),focus=(.45*v[:,:,0]+.30*v.max(2)+.25*v.mean(2)).astype('f2'))
def index_only(do_history=True):
 # Top K after excluding unsupported assays, using a prefix only where
 # it provably contains all K retained neighbours, and a full re-search otherwise.
 reg=setup_roles();h=clean_history()
 stats=[]
 for arm in (['training']if do_history else [])+list(PANELS_LATE):
  masks=[]
  for j,d in batches(arm):
   role=reg['fold'][j:j+len(d['origin'])]if arm=='training'else np.full(len(d['origin']),4,dtype='i4')
   masks.append(reg['keep'][role[:,None],d['index']].sum(1))
  v=np.concatenate(masks)
  stamp(arm,len(v),np.percentile(v,[0,1,5,25,50]),int((v<PREFIX).sum()))
  if arm=='training':
   q=reg['origin']
   mapped=np.full(len(h['index']),-1,dtype='i4');mapped[q]=reg['fold']
   use=mapped[h['q']]>=0
   sel=reg['bank'][mapped[h['q'][use]],h['t'][use]]
   stamp('masked pair status',len(sel),int((~sel).sum()),int(h['y'][use][~sel].sum()))
if __name__=='__main__':index_only()

