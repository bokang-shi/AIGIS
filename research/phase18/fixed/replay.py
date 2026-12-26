"""Rebuild historical grouped capture and exported local-policy decisions independently.
All transformations occur in a private process. Original model files and modules stay unmodified.
"""
from bench import *
import ctypes as ct,inspect,types
from functools import lru_cache
from scipy.sparse import csr_matrix
from scipy.special import softmax
from unittest.mock import patch
sys.path.append(str(R/'phase11/2026-12-12/lib'))
from aigis.phase17 import anchored,competition,studies
from aigis.phase17.memory import support
from aigis.phase17.local import Local
from aigis.phase17.slates import Slate
from aigis.phase17.calibration import select

LEFT,RIGHT=np.triu_indices(10,1)
DLL=R16/'contrast16.dll'
@lru_cache(1)
def solver():
 assert sha(DLL)=='e39565b694afc927bae716ba9225b6ed95280c5977f8cd541cf4ebef855300fa'
 dll=ct.CDLL(str(DLL));dll.solve10.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p];dll.solve10.restype=ct.c_int
 return dll
def dose_order(ids,e,p,eff,multiplier=4.5):
 prior,loc,s=select(ids,e.astype('f'),p.astype('f'))
 left,right=loc[:,LEFT].astype('i4'),loc[:,RIGHT].astype('i4')
 mn=np.minimum(left,right);idx=mn*(2*ids.shape[1]-1-mn)//2+abs(right-left)-1
 d=take(eff,idx)*np.sign(right-left).astype('f')
 gaps=np.ascontiguousarray(s[:,LEFT]-s[:,RIGHT]+multiplier*d,'f')
 perm=np.empty((len(ids),10),'i4')
 if solver().solve10(len(ids),gaps.ctypes.data,perm.ctypes.data):raise ValueError('invalid dose gap')
 chosen=take(loc,perm)
 assert np.array_equal(np.sort(chosen,1),np.sort(loc,1))
 return chosen,loc
def challenge(k,q,ids,heads):
 out=[];cols=None
 for mode in ('balanced_reported','binary_reported','binary_probed','binary_confirmed'):
  z=read(U/f'conditional_safe/fold{k}/{mode}.npz')
  assert np.array_equal(q,z['q']) and np.array_equal(z['ids'],take(ids,z['slots']))
  if cols is None:cols=z['slots']
  else:assert np.array_equal(cols,z['slots'])
  out.append(z['score'])
 return competition.project(Slate(ids,(),None),heads,cols,out)
def decode(ids,e,p,eff,utility):
 loc,raw=dose_order(ids,e,p,eff)
 new=competition.exchange(loc,utility,protect=4,limit=3,cost=.46)
 return take(ids,raw),take(ids,loc),take(ids,new)
def current(q,ids):
 return read(G/f'retrained/adapt_views/fold{q}/all_4187/read.npz')
def output(records,name,q,x):
 if name not in records:records[name]=np.full((N,*x.shape[1:]),-1,x.dtype)
 records[name][q]=x
def peer_inputs():
 ss=read(C/'joint_response/adapt_views.npz','a','b','x_discount','available','solo','sim','ids')
 v=read(C/'episodes/adapt_views-peer.npz','ids','binary_study','binary_compound','potency_study','potency_compound')
 assert np.array_equal(v['ids'],ss['ids'])
 act=.55*v['binary_study']+.45*v['binary_compound']
 potency=.5*v['potency_study']+.5*v['potency_compound']
 gate=expit(22*(.44-ss['sim'][:,:1]))
 loc=np.argsort(-np.where(ss['available'],ss['solo'][:,:,0],-1.e6),1)[:,:14]
 scale=take(ss['solo'][:,:,1],loc).std(1,keepdims=True).clip(.15,2.5)
 assert ss['available'].sum(1).min()>=14 and not ss['available'][:,46:].any()
 signed=scale*(.5*np.arcsinh(28*act)+.5*np.arcsinh(28*potency))
 move=gate*signed.clip(min=0.)
 c=read(T/'cold/global/priority01.npz','ids','sd','within')
 ix=np.full((N,TGT+1),-1,'i2');row=np.arange(N)[:,None]
 ix[row,c['ids']]=np.arange(c['ids'].shape[1])
 pos=take(ix,ss['ids'])
 within=np.where((pos<0)|(ss['ids']<0),0.,take(c['sd']*c['within'],pos))
 return dict(ids=ss['ids'],entry=ss['a']+.45*ss['x_discount'],priority=ss['b']+.08*within,boost=.68*move,study_active=act,potency=potency,available=ss['available'],study_signed=gate*signed)
def captured(x,a):
 ids=x['ids'];assert np.array_equal(ids,read(STAGES,'ids')['ids'])
 arms={};scores={};container={}
 for k in range(4):
  fit=G/f'retrained/adapt_views/fold{k}'
  h=read(fit/'all_4187/read.npz')
  q=h['q'];assert np.array_equal(q,np.flatnonzero(a['fold']==k))
  u=ids[q];assert np.array_equal(u,h['ids'])
  d=read(fit/'dose.npz');assert np.array_equal(d['ids'],u)
  utility=challenge(k,q,u,h)
  output(scores,'challenge',q,utility)
  for z in ('active','observed','conditional','weak','residual','rank'):output(scores,z,q,h[z])
  old=x['available'][q];assert np.array_equal(old,(u>=0)&(np.arange(72)<46))
  E=x['entry'][q];P=x['priority'][q];W=x['boost'][q]
  # Same membership, test the precise direction of the mask in the historical procedure.
  for tag,weight in [('capture_all',W),('capture_46',W*old),('capture_none',0.)]:
   raw,pre,post=decode(u,E,P+weight,d['effects'],utility)
   output(arms,tag+'_raw',q,raw);output(arms,tag+'_pre',q,pre);output(arms,tag,q,post)
 expected=read(U/'budget/capture.npz','incumbent','balance')
 for left,right in [('capture_all_pre','incumbent'),('capture_all','balance')]:
  log('historical match test',left,np.count_nonzero((arms[left]!=expected[right]).any(1)))
  np.testing.assert_array_equal(arms[left],expected[right])
 assert np.array_equal(arms['capture_all'],a['orig'])
 return arms,scores
def source_patch():
 source=inspect.getsource(anchored.anchor_votes)
 old='p0, ok, weight=0.68)'
 assert source.count(old)==1
 replacement=source.replace(old,'p0, valid, weight=0.68)')
 ctx=dict(vars(anchored));exec(compile(replacement,'<study_on_all_valid>','exec'),ctx)
 return ctx['anchor_votes']
def replay_live(a,x,scores):
 history=R/'phase15_promotion_2026-12-20/witness/full/history.npz'
 hist=read(history,'support')
 dev=read(R16/'devpanel.npz','specific_witness','ids','raw_model_response','fold')
 full=read(R16/'pre32/dev.npz')
 # The three query kernels must draw from different groups. Labels are the public development records only.
 role={n:read(C/f'role_memory/{n}.npz','idx','value')for n in ('multiview','chem','select')}
 for n,m in role.items():
  j=m['idx'][:,:32];assert (a['fold'][j]!=a['fold'][:,None]).all()and(a['groups'][j]!=a['groups'][:,None]).all()
 positive=csr_matrix((a['signed']==1).astype('f'));negative=csr_matrix((a['signed']==-1).astype('f'))
 article=softmax(read(R/'phase15_2026-12-19/fusion/heads/source.npz','score')['score'],axis=1)[:N,1]
 docs=read(C/'response/dice_384.npz','ids','sim')
 log('rebuilding study contrasts from frozen references')
 ref=studies.measured_library(R,len(np.load(R16/'molecular/packed.npy',mmap_mode='r')))
 edited=source_patch();arms={};diags=[];extra={}
 for k in range(4):
  fold=read(G/f'nested/adapt_views/group{k+6}/fold{k}.npz')
  q=fold['query'];u=fold['ids'];assert np.array_equal(u,x['ids'][q])and np.array_equal(q,np.flatnonzero(a['fold']==k))
  slate=Slate(u,tuple(fold['names']),np.moveaxis(fold['x'],0,-1))
  h=read(G/f'retrained/adapt_views/fold{k}/all_4187/read.npz')
  ef=read(G/f'retrained/adapt_views/fold{k}/dose.npz','effects')['effects']
  ac,pt=ref.contrasts(docs['ids'][q],docs['sim'][q],u)
  da=float(np.max(abs(ac-x['study_active'][q])));dp=float(np.max(abs(pt-x['potency'][q])))
  assert max(da,dp)<8.e-6,(da,dp)
  votes={n:support(v['idx'][q,:32],v['value'][q,:32],positive,negative,u) for n,v in role.items()}
  change=competition.Challenge.load(U/f'conditional_safe/fold{k}')
  utility=change.utility(slate,article[q],h,votes,(ac,pt))
  np.testing.assert_allclose(utility,scores['challenge'][q],rtol=1.e-5,atol=1.e-5)
  base=dev['specific_witness'][q]
  assert np.array_equal(dev['ids'][q],u[:,:46]) and np.all(dev['fold'][q]==k)
  z={name:val[q,:32]if val.ndim==2 and val.shape[1]==64 else val[q]for name,val in full.items()}
  np.testing.assert_allclose(z['src'][:,1],article[q],atol=1.e-6)
  loc=Local.load(R16/'forests/solo01',R16/'tuned/solo_r1/map.npz',fold=k,threads=THREADS)
  delta=loc.proposal(z,u[:,:46],base,dev['raw_model_response'][q],hist['support'])
  inputs=slate,article[q],h,votes['multiview'],(ac,pt)
  for family in ('supported','witness'):
   def run():
    if family=='supported':return loc.anchor(*inputs,base,delta)
    return anchored.anchor_votes(*inputs,base)
   e,p=run()
   if family=='supported':
    archive=read(U/f'local_supported_{k}.npz')
    assert np.array_equal(q,archive['q'])
    np.testing.assert_allclose(e,archive['entry'],rtol=1.e-5,atol=1.e-5)
    np.testing.assert_allclose(p,archive['priority'],rtol=1.e-5,atol=1.e-5)
    output(extra,'live_entry',q,e);output(extra,'live_priority',q,p)
   with patch.object(anchored,'anchor_votes',edited):e2,p2=run()
   np.testing.assert_array_equal(e,e2)
   affected=(p!=p2)&(u>=0)
   # The supported rule re-centres against a fixed group of 12. A changed tail can also shift this centre.
   s={'fold':k,'rule':family,'queries':len(q),'active_max_diff':da,'dose_max_diff':dp,
      'entry_changed':np.sum(e!=e2),'priority_changed_46':np.sum(affected[:,:46]),'priority_changed_tail':np.sum(affected[:,46:]),
      'queries_priority_changed':np.sum(affected.any(1)),'nonzero_response_tail':np.sum((ac[:,46:]!=0)|(pt[:,46:]!=0))}
   for tag,ee,pp in [('46',e,p),('all',e2,p2)]:
    name='live_'+family+'_'+tag
    raw,pre,post=decode(u,ee,pp,ef,utility)
    for label,item in [('_raw',raw),('_pre',pre),('',post)]:output(arms,name+label,q,item)
   for step in ['_raw','_pre','']:
    m='live_'+family+'_';before=arms[m+'46'+step][q];after=arms[m+'all'+step][q]
    s['changed'+step]=np.sum((before!=after).any(1));s['membership_changed'+step]=np.sum((np.sort(before,1)!=np.sort(after,1)).any(1))
   diags.append(s)
   log(k,family,'tail boost',s['priority_changed_tail'],'raw, postdose, postexchange',s['changed_raw'],s['changed_pre'],s['changed'])
  del fold,slate
 archive=read(U/'local_complete.npz','supported_before','supported')
 np.testing.assert_array_equal(arms['live_supported_46_pre'],archive['supported_before'])
 np.testing.assert_array_equal(arms['live_supported_46'],archive['supported'])
 old=read(U/'budget/anchored.npz','balance')
 np.testing.assert_array_equal(arms['live_witness_46'],old['balance'])
 return arms,diags,extra
def make_rows(a,p,x,arms):
 y=labels(a,x['ids']);j=np.arange(N)[:,None];rows=[];ext=[]
 for tag,o in arms.items():
  parts=tag.split('_');end='_'+parts[-1] if parts[-1]in ('pre','raw')else ''
  base=('capture_all' if tag.startswith('capture')else '_'.join(parts[:2])+'_46')+end
  r=row(a,tag,o,arms[base],scope='later',refname=base)
  m=metrics(a,o);pairs=(x['ids'][:,:,None]==o[:,None,:]);assert np.all(pairs.sum(1)==1)
  ii=pairs.argmax(1)
  v=labels(a,o)>0
  ap=v*v.cumsum(1)/np.arange(1,11)/a['n'].clip(1)[:,None]
  r.update(tail_in_top=(ii>=46).sum(),tail_active=(v&(ii>=46)).sum(),tail_map=(ap*(ii>=46)).sum()/(a['n']>0).sum(),delta_incumbent=(m['map10'][a['n']>0].mean()-.7407185972089461))
  rows.append(r)
  if not end:
   w=row(p,tag,pooled_later(p,o),scope='pooled')
   w['pooled_design']='unchanged earlier rankings'
   ext.append(w)
   log(tag,r['map10'],r['changed'],r['tail_active'],w['map10'])
 return table('study_mask',rows),table('study_vs_pooled',ext)
def main():
 a=bank();p=bank(True);x=peer_inputs()
 arms,scores=captured(x,a)
 idpath=OUT/'scores.npz';put(idpath,**scores,**x)
 log('capture boost',np.count_nonzero(x['boost'][:,46:]),'changed',np.count_nonzero((arms['capture_all']!=arms['capture_46']).any(1)))
 save=OUT/'capture_orders.npz';put(save,**arms)
 if '--capture' in sys.argv:
  make_rows(a,p,x,arms);return
 alt,diags,features=replay_live(a,x,scores);arms.update(alt)
 file=OUT/'live_orders.npz';put(file,**alt,**features)
 rows=make_rows(a,p,x,arms)
 done('study_replay',[save,file,idpath,*rows,table('study_diagnostics',diags)],
      capture_boosted_tail=np.count_nonzero(x['boost'][:,46:]),
      code={f.name:sha(f) for f in [HERE/'replay.py',HERE/'bench.py',DLL,Path(anchored.__file__),Path(studies.__file__),Path(competition.__file__)]})
if __name__=='__main__':main()
