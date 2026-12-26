"""Prepare a label-free, caller-independent four-vector calibration reference."""
from joint_scope_inputs18 import *
from joint_lineage18 import signals
from joint_context18 import reduce_bank,reference
PLAN=HERE/'joint_fixed_inputs.json'
SEED='rarity/constant_ranks.npz'
FIX=('joint_fixed_prior18.py','JOINT_FIXED_PLAN.md')
C=(0,1,5,2,3,4)
N=20429
def root(local=False):return roots(local)['results']/'fixed_comparison'
def library(local=False):return roots(local)['results']/'first_library/paced/deep/views'
def local_seed():
 book=verify()
 p=ROOT/'publication';note=p/'journal/structure_nomination_history.json';f=p/'results/spatial/historical.npz'
 receipt=load(note);assert receipt['population']==16384
 assert list(receipt['files'].values())==[sha(f)]
 d=read(f,'site_all','cover_standard_all','site','cover_standard','site_counts','cover_standard_counts','known','axis_sha256')
 assert d['axis_sha256'].item()==AXIS
 clk=read(locate(book,'personal/publication/models/market/rates.npz',True),'site_counts','cover_standard_counts','known')
 for k in clk:np.testing.assert_array_equal(clk[k],d[k]if k=='known'else d[k].sum(0))
 a,b,c,e=(d[k][:,:depth]for k,depth in zip(('site_all','cover_standard_all','site','cover_standard'),(10,10,12,12)))
 assert not d['known'][c].any()and not d['known'][e].any()
 X=signals(a,b,c,e)
 mean=(np.asarray(X.astype('f8').sum(0)).ravel()/16384).astype('f')
 assert mean.shape==(N,)and (mean>=0).all()
 loc=roots(True)['queries'];cal=loc/SEED
 save(cal,dict(mean=mean,known=d['known'],axis=np.asarray(AXIS)))
 views={};src=library(True)
 for slot in range(1,8):
  log=src/f'part{slot}.json';q=load(log)
  assert q['source']['slot']==slot and q['source']['era']=='history'and q['shape'][1:]==[8,184]
  views[log.name]=sha(log)
 reg=loc/'first_library/mixed_roster.npz'
 assert sha(reg)==load(HERE/'series_deep_inputs.json')['registration']
 return dict(axis=AXIS,site=sha(f),journal=sha(note),seed=sha(cal),views=views,code={k:sha(HERE/k)for k in FIX},
     base=sha(BOOK),registration=sha(reg),rank_mass=float(mean[~d['known']].sum()))
def validate():
 sig=load(PLAN)
 assert sig['axis']==AXIS and sig['base']==sha(BOOK)and set(sig['code'])==set(FIX)
 for k,h in sig['code'].items():pin(HERE/k,h)
 verify()
 return sig
def historical(raw,axis):
 assert raw.ndim==3 and raw.shape[1:]==(8,184)
 assert axis.shape==(18900,)and (np.diff(axis)>0).all()and axis.min()>=0 and axis.max()<N
 assert raw.min()>=0 and raw.max()<len(axis)
 known=np.ones(N,bool);known[axis]=False
 x=reduce_bank(axis[raw[:,C]].astype('i2'),known)
 return reference(x)['total']
def run():
 sig=validate();folder=root();log=folder/'prior.json';out=log.with_suffix('.npz')
 if log.exists():
  note=load(log);assert note['plan']==sha(PLAN)
  pin(out,note['data']);print('prior verified',sha(log));return
 q=roots()['queries']
 reg=read(pin(q/'first_library/mixed_roster.npz',sig['registration']),'risk','reps','cluster','existing','supplement')
 assert len(reg['reps'])==36205 and len(reg['cluster'])==39107 and reg['risk'].sum()==18900
 np.testing.assert_array_equal(reg['cluster'][reg['reps']],np.arange(len(reg['reps'])))
 selected=np.zeros(39107,bool);selected[reg['reps']]=True
 once=np.zeros(len(selected),'i4')
 axis=np.flatnonzero(reg['risk']);totals=np.zeros((3,N),'f8')
 for name,hash0 in sig['views'].items():
  p=pin(library()/name,hash0);info=load(p)
  d=read(pin(p.with_suffix('.npz'),info['data']),'ids','axis','row')
  np.testing.assert_array_equal(axis,d['axis']);ids=d['ids'];i=d['row']
  assert digest(i)==info['rows']and digest(d['axis'])==info['axis']
  assert list(ids.shape)==info['shape']and len(ids)==len(i)and len(i)==len(np.unique(i))
  slot=info['source']['slot']
  goal=reg['existing']if slot==1 else reg['supplement'][(slot-2)*35887//6:(slot-1)*35887//6]
  np.testing.assert_array_equal(i,goal);once[i]+=1
  totals+=historical(ids[selected[i]],axis)
  print('read',slot,len(i),int(selected[i].sum()),flush=True)
 assert np.all(once==1)
 frozen=read(pin(q/SEED,sig['seed']));known=frozen['known']
 assert frozen['axis'].item()==AXIS and known.sum()==1593
 terms=(totals/len(reg['reps'])).astype('f')
 terms[:,known]=0.
 assert np.isfinite(terms).all()and (terms>=0).all()and (terms[2]<=1).all()
 assert np.min(terms[1]-terms[0]**2)>-1.e-6
 prior=np.vstack([frozen['mean'],terms])
 save(out,dict(prior=prior,axis=frozen['axis'],known=known))
 text(log,dict(plan=sha(PLAN),data=sha(out),counts=[16384,36205],axis=AXIS,
     max=prior.max(1).tolist(),total=prior.sum(1,dtype='f8').tolist(),support=(prior>0).sum(1).tolist(),
     known=digest(known),prior=digest(prior)))
 print('committed',sha(log),sha(out))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');args=p.parse_args()
 if args.register:
  sig=local_seed();text(PLAN,sig);print('plan',sha(PLAN),sig['seed'],sig['rank_mass'])
 else:run()
