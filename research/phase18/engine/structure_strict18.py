"""Sensitivity to ambiguous structural labels, rebuilt before evaluating either dated roster."""
from structure_rank18 import *
QUALIFIED='4a690b7e68eb3cfc47dce78b6c9392ac2077610f0ac4b26696969c0503d1745c'
KINDS=('strict','unique')
def qualify(kind):
 v=library()
 src=PRIVATE/'registry/geometry/contact23/qualification.npz'
 assert sha(src)==QUALIFIED
 g=read(src,'recipient','entity','sha','axis_sha256','admit')
 for k in ('recipient','entity'):assert np.array_equal(g[k],v[k])
 assert str(g['sha'])==BANK and str(g['axis_sha256'])==str(v['axis_sha256'])
 mask=g['admit'][KINDS.index(kind)]
 idx,r=np.unique(v['entity'][mask],return_inverse=True)
 small={k:v[k][idx]for k in ('fp','neutral','ccd','original','scaffold','smiles')}
 small.update(entity=r.ravel().astype('i4'),recipient=v['recipient'][mask],evidence=v['evidence'][mask],
   frequency=np.bincount(r.ravel()),acc=v['acc'],axis_sha256=v['axis_sha256'])
 assert small['recipient'].size==(10718 if kind=='strict'else 12712)
 if kind=='strict':assert len(idx)==8347 and len(np.unique(small['recipient']))==1792
 return small,idx
def train(kind):
 tag='library23_'+kind
 if (J/(tag+'.json')).is_file():verified(tag);return
 tic=time.time();v,ix=qualify(kind)
 path=M/'structure23/controls'/kind;h,r=material()
 d=np.unique(v['recipient']);assert h['covered'][d].all()
 stamp(kind,len(ix),len(d))
 b=calibrate(v)
 f=path/'background.npz'
 save(f,**b,bank=BANK,axis=v['axis_sha256'],donors=d,source=ix,admit=QUALIFIED,regime=kind)
 files=[f];parts={}
 for arm in (('sequence','participants','scrambled') if kind=='strict'else ('participants',)):
  raw,k=build(d,arm,h,r,parts)
  assert raw.shape==k.shape==(len(d),20429)
  gain=np.linalg.norm(k,axis=0).clip(.055).astype('f')
  op=path/(arm+'.npz')
  save(op,conditional=k.astype('f2'),traditional=raw.astype('f2'),scale=gain,donors=d,arm=arm,
       bank=BANK,axis=v['axis_sha256'],admit=QUALIFIED,regime=kind)
  files.append(op)
  stamp('built',kind,arm,round(time.time()-tic,1))
  del raw,k;gc.collect()
 done(tag,files,chemicals=len(ix),receptors=len(d),pairs=len(v['recipient']),source=BANK,admit=QUALIFIED,
   seconds=time.time()-tic,seed=803117,annotations=TAGS,roles=ROLE)
def predict(kind,name):
 base='library23_'+kind
 tag=base+'_'+name
 if (J/(tag+'.json')).is_file():verified(tag);return
 fitted=verified(base,False)
 def fitfile(method):
  p=M/'structure23/controls'/kind/(method+'.npz')
  assert sha(p)==fitted['files'][p.relative_to(R).as_posix()]
  z=read(p)
  assert str(z['admit'])==QUALIFIED and str(z['regime'])==kind and str(z['bank'])==BANK
  return z
 known=active_bank();tic=time.time()
 v,ix=qualify(kind);background=fitfile('background')
 assert np.array_equal(ix,background['source'])
 store,common,short=raw_scores(name,v,background,registered(name),known)
 dst=O/'structure23'/name
 files=[]
 def capture(values):
  for key,g in values.items():
   assert len(g['top'])==PANELS_LATE[name][1]
   assert all(np.all(np.isfinite(x))for x in g.values())
   assert np.all((g['top']>=0)&(g['top']<len(known)))and not known[g['unsupported']].any()
   for k in ('top','unsupported'):assert (np.diff(np.sort(g[k],axis=1),axis=1)>0).all()
   f=dst/(kind+'_'+key+'.npz')
   save(f,**g,**common,method=kind+'_'+key,registry=v['axis_sha256'],bank=BANK,admit=QUALIFIED,query=PANELS_LATE[name][0])
   files.append(f)
 capture(store);del store
 for method in (('participants','sequence','scrambled')if kind=='strict'and name=='offaxis'else ('participants',)):
  capture(propagate(name,method,v,fitfile(method),known,short))
 done(tag,files,source=BANK,admit=QUALIFIED,query=PANELS_LATE[name][0],seconds=time.time()-tic,
      aliases=int((common['omitted']>0).sum()),methods=[f.stem for f in files])
if __name__=='__main__':
 import torch
 assert SCOPE=='publication'
 torch.set_num_threads(TH)
 with threadpool_limits(limits=TH,user_api='blas'):
  if SLOT<3:train(KINDS[SLOT-1])
  else:predict(*tuple((k,n)for k in KINDS for n in DOMAINS)[SLOT-3])

