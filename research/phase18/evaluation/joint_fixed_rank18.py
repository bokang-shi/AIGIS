"""Replay fixed enrichment and the matched zero-signal baseline, without labels."""
from joint_scope_inputs18 import *
import joint_scope_rank18 as worker
import joint_fixed_prior18 as preset
import joint_fixed_vote18 as method
import gc
CODE=('joint_fixed_vote18.py','joint_fixed_rank18.py','joint_scope_rank18.py','joint_panel_evidence18.py')
def contract(slot):
 mode,lo,hi=part(slot)
 return dict(mode=mode,slot=slot,lo=lo,hi=hi,book=sha(BOOK),plan=sha(preset.PLAN),axis=AXIS,
    code={k:sha(HERE/k)for k in CODE})
def prior(known,local=False):
 log=preset.root(local)/'prior.json'
 v=load(log)
 assert v['plan']==sha(preset.PLAN)and v['axis']==AXIS and v['counts']==[16384,36205]
 a=read(pin(log.with_suffix('.npz'),v['data']))
 x=method.prepared(a,known)
 assert digest(known)==v['known']and digest(x)==v['prior']
 return x,sha(log)
def part(slot):
 assert 1<=slot<=4
 return ('mixed',15917*(slot-1),15917*slot)if slot<4 else ('forward',0,24495)
def rank(h,at,prior):
 active=np.flatnonzero(((h.p[at]>=0)&(h.w[at]>.33)).any(1))
 assert len(active)>0
 rows=at[active];q=h.rows[rows]
 p=h.p[rows];w=h.w[rows];used=(p>=0)&(w>.33)
 keys,rev=np.unique(h.mapping[p[used]],return_inverse=True)
 assert keys.min()>=0 and np.array_equal(p[used],h.reps[h.mapping[p[used]]])
 if not h.external:assert not np.any(used&(h.mapping[p]==h.mapping[q,None]))
 members=h.reps[keys]
 near=np.full_like(p,-1);near[used]=rev.reshape(-1)
 count=np.zeros(len(at),'i4');count[active]=used.sum(1)
 pool=worker.lineage.signals(h.orient[members,0],h.orient[members,1],h.first[members],h.solo[members])
 field=worker.csr(h);bank=field[members];query=field[q];del field
 values=dict(voters=count);print('voters',len(members),'active',len(rows),flush=True)
 for option in method.OPTIONS:
  initial={k:h.pred[k][at].astype('i2')for k in ANCHORS}
  before=time.monotonic()
  for i in range(0,len(rows),1536):
   sl=slice(i,i+1536);selection=rows[sl];ids=q[sl]
   choices,details=method.conditional(h.known,prior,(pool,bank),query[sl],h.pred['correct'][selection],
    h.pred['broad'][selection],h.early[ids],h.first[ids],h.solo[ids],h.gate[selection],near[sl],w[sl],option=option)
   for k in ANCHORS:initial[k][active[sl]]=choices[k]
   if i%6144==0:print('block',option,i,round(time.monotonic()-before,2),flush=True)
  for key,x in initial.items():
   original=h.pred[key][at]
   worker.locked(original,x,h.known);worker.equal(original[count==0],x[count==0])
   values[option+'_'+key+'_base']=x
 return values
def main(slot,probe=False,local=False):
 if not __debug__:raise RuntimeError('Require assertions')
 assert not local or probe
 mode,lo,hi=part(slot)
 sig=preset.validate();book=verify()
 f=preset.root(local)/f'block{slot}.json';source=contract(slot)
 h=worker.prepare(book,mode,local)
 if probe and not (f.parent/'prior.json').exists():
  assert local
  # Contract exercise only, independent of benchmark outcomes.
  seed=read(pin(roots(True)['queries']/preset.SEED,sig['seed']))
  x=seed['mean'].copy();x[seed['known']]=0.
  prior0=np.vstack([seed['mean'],x,x,x.clip(0,1)])
  source['prior']='local contract test'
 else:
  prior0,source['prior']=prior(h.known,local)
 if f.exists()and not probe:
  z=load(f);assert z['source']==source
  pin(f.with_suffix('.npz'),z['file']);print('verified prior',slot);return
 at=np.arange(lo,hi,dtype='i4')
 if probe:at=np.unique(np.r_[at[:45],at[-45:],np.flatnonzero(~np.isin(at,h.active))[:3]+lo])
 print('start',slot,len(at),source['prior'],flush=True)
 a=rank(h,at,prior0);gc.collect()
 # The semantic layer uses unchanged active rows. It only needs a nonzero
 # eligibility flag at positions where the original library had voters.
 later=worker.semantic(h,book,at,dict(a,whole_count=a['voters']))
 a.update(later,index=h.rows[at].astype('i4'),arm=h.arm[h.rows[at]],origin=h.origin[h.rows[at]].astype('i4'))
 checks={}
 for s in method.OPTIONS:
  for k in ANCHORS:
   x=a[s+'_'+k+'_final']
   b=h.expected[k+'__peers_deadline'][at]
   worker.locked(b,x,h.known)
   worker.equal(x[a['voters']==0],b[a['voters']==0])
   checks[s+'_'+k]=int(np.any(x!=b,1).sum())
 print('compared',checks,flush=True)
 if probe:return
 out=f.with_suffix('.npz')
 save(out,a);text(f,dict(source=source,changes=checks,arrays={k:digest(v)for k,v in a.items()},file=sha(out)))
 print('committed',slot,sha(f))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--slot',required=True,type=int);p.add_argument('--probe',action='store_true');p.add_argument('--local',action='store_true')
 main(**vars(p.parse_args()))

