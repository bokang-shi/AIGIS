"""Independent chemical evidence from confirmed pre-2024 human contacts.

The reference assets contribute additional interactions. This is not an
interaction-free or held-receptor training condition. Never use these structures
on the controlled masks or an older temporal evaluation.
"""
from structure_strict18 import *
CONFIRM='6ca77d45d8aec99bc9c112baeecb0a530f7c1325c6d76d6600b277a6c9fbc0ce'
def confirmed(broad=False):
 v=library()
 src=PRIVATE/'registry/geometry/contact23/qualification.npz'
 approval=PRIVATE/'chemistry/contact23/confirmation.npz'
 assert sha(src)==QUALIFIED and sha(approval)==CONFIRM
 g=read(src,'recipient','entity','sha','axis_sha256','admit','strict','event')
 ok=read(approval,'approved')['approved']
 assert len(ok)==len(g['event'])==43727 and ok.sum()==32504
 for k in ('recipient','entity'):assert np.array_equal(g[k],v[k])
 assert str(g['sha'])==BANK and str(g['axis_sha256'])==str(v['axis_sha256'])
 fault=np.bincount(g['event'][~ok],minlength=len(v['entity']))>0
 mask=g['admit'][int(broad)]&~fault
 idx,r=np.unique(v['entity'][mask],return_inverse=True)
 small={k:v[k][idx]for k in ('fp','neutral','ccd','original','scaffold','smiles')}
 assert not np.isin(small['ccd'],['III','RNA','DNA','NUC']).any()
 small.update(entity=r.ravel().astype('i4'),recipient=v['recipient'][mask],evidence=v['evidence'][mask],
     frequency=np.bincount(r.ravel()),acc=v['acc'],axis_sha256=v['axis_sha256'])
 if not broad:
  assert (len(idx),len(mask.nonzero()[0]),len(np.unique(small['recipient'])))==(8310,10069,1412)
 return small,idx
def run(name,broad=False):
 assert SCOPE=='publication' and name in DOMAINS
 kind='broad' if broad else 'strict'
 tag='confirmed23_'+kind+'_'+name
 if (J/(tag+'.json')).is_file():verified(tag);return
 tic=time.time();v,ix=confirmed(broad);donors=np.unique(v['recipient'])
 q=registered(name);known=active_bank()
 b=dict(**calibrate(v),donors=donors)
 out,common,_=raw_scores(name,v,b,q,known)
 files=[];folder=O/'atlas'/name
 for k,values in out.items():
  for a in ('top','unsupported'):
   assert (np.diff(np.sort(values[a],axis=1),axis=1)>0).all()
  assert not known[values['unsupported']].any()
  p=folder/(kind+'_'+k+'.npz')
  save(p,**values,**common,query=PANELS_LATE[name][0],registry=v['axis_sha256'],bank=BANK,admit=QUALIFIED,approval=CONFIRM)
  files.append(p)
 f=folder/(kind+'_calibration.npz');save(f,**b,source=ix);files.append(f)
 done(tag,files,approval=CONFIRM,code=sha(Path(__file__)),query=PANELS_LATE[name][0],seconds=time.time()-tic,
      pairs=len(v['recipient']),receptors=len(donors),entities=len(ix),aliases=int((common['omitted']>0).sum()))
if __name__=='__main__':
 import torch,sys
 torch.set_num_threads(TH)
 with threadpool_limits(limits=TH,user_api='blas'):
  run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='broad')

