"""Independent archive verification of the fixed and zero background controls."""
from joint_scope_inputs18 import *
import joint_scope_verify18 as baseline
import joint_fixed_rank18 as worker
import joint_fixed_prior18 as preset
import joint_fixed_vote18 as frozen
import math
folder=preset.root(True)
scope=output(True)/'assessment'
def record(note,f,h=None):
 if h is not None:pin(f,h)
 if f.is_relative_to(folder)and f.suffix in ('.tsv','.json'):k,base='remote',folder
 elif f.is_relative_to(ROOT):k,base='runtime',ROOT
 elif f.is_relative_to(HERE):k,base='code',HERE
 else:raise ValueError(f)
 note[k][f.relative_to(base).as_posix()]=sig=sha(f)
 return sig
def initial(note):
 p=load(HERE/'joint_fixed_check.json')
 assert sum(p['validated'].values())==5680 and len(p['probe'])==8
 for f,k in [('joint_fixed_check18.py','script'),('joint_fixed_vote18.py','api'),('joint_dilution.json','dilution')]:
  record(note,HERE/f,p[k])
 record(note,HERE/'joint_fixed_check.json')
 sig=preset.validate()
 deep=load(HERE/'series_deep_release.json')
 for k,h in sig['views'].items():assert deep['remote']['views/'+k]==h
 record(note,HERE/'series_deep_release.json')
 for k,h in sig['code'].items():record(note,HERE/k,h)
 reg=baseline.PRIVATE/'first_library/mixed_roster.npz'
 record(note,reg,sig['registration'])
 with np.load(reg)as f:assert len(f['reps'])==36205 and len(f['index'])==39107
 record(note,HERE/'joint_scope_release.json')
 prev=load(HERE/'joint_scope_release.json')
 report=record(note,scope/'report.json',prev['remote']['assessment/report.json'])
 prior=record(note,folder/'prior.json',p['prior'])
 info=load(folder/'prior.json');db=folder/'prior.npz';record(note,db,info['data'])
 seed=baseline.PRIVATE/preset.SEED
 record(note,seed,sig['seed']);old=read(seed)
 obj=read(db);terms=frozen.prepared(obj,old['known'])
 assert info['prior']==digest(terms)and info['known']==digest(old['known'])and info['counts']==[16384,36205]
 np.testing.assert_array_equal(old['mean'],terms[0]);np.testing.assert_array_equal(terms.max(1),info['max'])
 np.testing.assert_array_equal((terms>0).sum(1),info['support'])
 np.testing.assert_allclose(terms.sum(1,dtype='f8'),info['total'],rtol=1e-10,atol=1e-10)
 ref=ROOT/'publication/results/spatial/historical.npz'
 record(note,ref,sig['site']);record(note,ROOT/'publication/journal/structure_nomination_history.json',sig['journal'])
 with np.load(ref)as x:
  # Obtain mean rank frequencies directly from the independent histograms.
  # This avoids relying on the sparse ballot aggregation in the exported runtime.
  mean=np.zeros(20429)
  for key,w,n in (('site_all',.42,10),('cover_standard_all',.33,10),('site',.16,12),('cover_standard',.09,12)):
   counts=x[key+'_counts'][:n].astype('f8')
   assert np.all(counts.sum(1)==16384)
   mean+=(w/np.arange(1,n+1)**.82)@counts/16384
  np.testing.assert_allclose(mean,terms[0],rtol=4.e-7,atol=1.e-10)
 src=dict(prior=prior,scope=report,plan=record(note,preset.PLAN),audit=record(note,HERE/'joint_fixed_eval18.py'))
 for k in worker.CODE:record(note,HERE/k)
 print('verified',len(mean),'rank backgrounds',info['support'],sum(p['validated'].values()),'perturbation cells')
 return src
def collect(note,src):
 raw={k:baseline.local_counts(k)for k in MODES}
 blocks={};changes={}
 for slot in range(1,5):
  p=folder/f'block{slot}.json';blocks[p.name]=record(note,p)
  meta=load(p);assert meta['source']==dict(worker.contract(slot),prior=src['prior'])
  mode,lo,hi=worker.part(slot)
  v,_=raw[mode]
  for name in ('index','arm','origin','voters'):
   arr=v[name if name!='voters'else'voters_count'][lo:hi]
   assert meta['arrays'][name]==digest(arr)
  assert len(meta['arrays'])==12
  for h in meta['arrays'].values():baseline.valid(h)
  baseline.valid(meta['file'])
  for k,n in meta['changes'].items():changes[mode,k]=changes.get((mode,k),0)+n
 src['blocks']=blocks
 return changes
def metrics(note,src,changes):
 dest=folder/'assessment';p=dest/'report.json';record(note,p)
 card=load(p);s=card['source'];orders=s.pop('orders')
 assert s==src
 assert set(orders)==set(MODES)
 for k,v in orders.items():
  assert len(v)==8
  for h in v.values():baseline.valid(h)
 assert card['counts']==dict(exposure=48,metrics=232,effects=160,receptors=278)
 data={}
 for k,h in card['files'].items():
  f=dest/(k+'.tsv');record(note,f,h)
  data[k]=baseline.rows(f);assert len(data[k])==card['counts'][k]
 def key(r):return r['mode'],r['panel'],r['anchor'],r['scope'],r['stage']
 prior=scope/'metrics.tsv'
 record(note,prior,load(scope/'report.json')['files']['metrics'])
 controls={(*key(r),r['method']):r for r in baseline.rows(prior)}
 by={(*key(r),r['method']):r for r in data['metrics']}
 assert len(by)==232
 for k,x in controls.items():assert by[k]==x
 for k,y in by.items():
  if y['panel']=='supported_late':
   b=controls[(*key(y),'whole')]
   for t in ('A','W','A1','W1','map10','study','macro','recall','targets'):assert b[t]==y[t]
 for r in data['effects']:
  a,b=(by[(*key(r),r[n])]for n in ('method','control'))
  baseline.close(a['map10'],r['map10']);baseline.close(b['map10'],r['prior'])
  baseline.close(r['delta'],float(a['map10'])-float(b['map10']))
  for z in ('A','W','A1','W1','targets','study','macro','recall'):
   baseline.close(float(a[z])-float(b[z]),r['d'+z])
  for z in ('A','W'):
   baseline.close(int(r['gain_'+z])-int(r['loss_'+z]),r['d'+z])
 for r in data['exposure']:
  assert int(r['moved_direct'])==int(r['role_drift'])==0
  assert int(r['supported'])+int(r['unfamiliar'])==10*int(r['queries'])
  assert int(r['leaders'])<=int(r['affected'])<=int(r['active_voters'])
  assert int(r['membership'])<=int(r['affected'])<=int(r['changes'])<=int(r['unfamiliar'])
  assert int(r['membership'])<=int(r['replaced'])<=int(r['changes'])
  if r['panel']=='all'and r['stage']=='final':
   assert changes[r['mode'],r['method']+'_'+r['anchor']]==int(r['affected'])
 groups={}
 for v in data['receptors']:
  parent=v['mode'],'offaxis',v['anchor'],v['scope'],'final',v['method']
  groups.setdefault(parent,[]).append(v)
 for key0,m in groups.items():
  x=by[key0]
  assert len({r['protein']for r in m})==len(m)==int(x['proteins'])
  assert sum(int(r['A'])for r in m)==int(x['A'])
  assert sum(int(r['A'])>0 for r in m)==int(x['targets'])
  baseline.close(sum(float(r['credit'])for r in m),x['map10'])
 note.update(verified=src,rows=card['counts'])
 print('checked',sum(card['counts'].values()),'quantitative rows')
def main(stage,write):
 if not __debug__:raise RuntimeError('Assertions required')
 note=dict(code={},remote={},runtime={},axis=AXIS,script=sha(Path(__file__)))
 s=initial(note)
 if stage=='prior':return
 stats=collect(note,s)
 if stage=='blocks':return
 metrics(note,s,stats)
 if write:
  p=HERE/'joint_fixed_release.json';text(p,note);print('sealed',len(note['remote']),sha(p))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--stage',choices=('prior','blocks','full'),default='full')
 a.add_argument('--write',action='store_true');main(**vars(a.parse_args()))
