"""Contrast support protection with adaptive placement on paired development cases."""
from rank_value_assess18 import *
from slot_utility18 import assign,posterior
SEEDS=(99137,25251,61877)
EARLY='2021_04';CURRENT='2023_05'
def components(target,mode,proof):
 cut=EARLY if target==EARLY else CURRENT
 data=[]
 for seed in SEEDS:
  stem=f'{cut}_{mode}_{seed}';tag='admission_test_'+stem
  fit='admission_clock_'+stem;ref=verified(fit,False);r=verified(tag,False)
  f=O/'admission_clock'/stem/(target+'.npz')
  assert max(ref['config']['history'])<cut and sha(J/(fit+'.json'))==r['teacher']
  assert sha(f)==r['files'][str(f.relative_to(R))]
  proof[tag]=sha(J/(tag+'.json'))
  pred=read(f,'origin','q4')
  if data:assert np.array_equal(origin,pred['origin'])
  origin=pred['origin'];q=pred['q4'].astype('f')
  data.append(q[:,0]+.36*q[:,3]+.18*(q[:,1]-q[:,2]))
 return np.mean(data,axis=0),origin
def adjust(x,source):
 # The monotone reference map is fixed by the preceding development
 # window. Only reference values enter the location and scale.
 low,baseline,high=np.quantile(source,[.5,.70,.90])
 return ((x-baseline)/max(.35,high-low)*1.65).clip(-4.,2.)
def trees(target,mode,proof,iteration=1):
 where=R/'remote/publication'
 cut=EARLY if target==EARLY else CURRENT
 code=cut+'_'+mode
 f=where/'results/slot_value/forecasts'/code/(target+'.npz')
 m=where/'journal'/('slot_value_score_'+code+'.json')
 z=read(f);d=load(m);proof[m.name]=sha(m)
 assert d['source']==sha(Path(__file__).with_name('rank_value_fit18.py'))
 assert sha(f)==d['files'][f.relative_to(R/'remote').as_posix()]
 train=where/'journal'/('slot_value_fit_'+code+'.json')
 assert sha(train)==d['teacher']and max(load(train)['cfg']['training'])<cut
 s=z['scores'][:,iteration,:].astype('f')
 return {k:v for k,v in zip(z['columns'].tolist(),s.T)},z['origin']
def rates(name,ix,v,proof,tree=False):
 a={'baseline':support(v['confidence'])}
 for nm in ('series','support','chemical','mixed','shuffled'):
  reference,_=components(EARLY,nm,proof);x,order=components(name,nm,proof)
  assert np.array_equal(order,np.arange(len(x)))
  a[nm]=adjust(x[ix],reference)
 a['calendar']=.32*a['support']+.40*a['series']+.22*a['chemical']+.06*a['mixed']
 if tree:
  for nm in TREE_MODES:
   source,_=trees(EARLY,nm,proof);x,order=trees(name,nm,proof)
   assert np.array_equal(order,np.arange(len(order)))
   a['tree_'+nm]=adjust(posterior(x)[ix],posterior(source))
   if nm=='native':
    a['native']=posterior(x)[ix]+1.3
    a['cost']=np.log(.03+x['new_active'][ix])-.88*np.log(.04+2*x['cost'][ix])+.38
  a['tree']=.54*a['tree_native']+.46*a['tree_balanced']
  a['blend']=.59*a['tree']+.41*a['calendar']
 return a
def assessments(name,version):
 tag='utility_'+version+'_'+name
 if (J/(tag+'.json')).exists():verified(tag);return
 first=time.time()
 ix,z,v,q,risk,x,proof=build(name)
 a=rates(name,ix,v,proof,version=='tree')
 if version=='tree':a={k:w for k,w in a.items()if k not in ('baseline','series','support','chemical','mixed','shuffled','calendar')}
 data,keep,loc=panel(name);assert np.array_equal(loc,ix);masks=extra(name,data,keep)
 def iterall():
  for nm in ('sure','shield','minimal_first','empirical_first','sign_priority'):
   yield nm,z[nm]
  yield from assign(z,v,q,risk,x,a)
 rows=[];baseline={}
 for code,o in iterall():
  contract=hashlib.sha256(o.astype('<i2').tobytes()).hexdigest()
  for s,mask in masks.items():
   row,p,_=scorecard(name,data,mask,o,ix,risk,s)
   if code=='sure':baseline[s]=row['map10']
   row.update(policy=code,delta=row['map10']-baseline[s],digest=contract)
   rows.append(row)
 files=[F/'slot_value'/(version+'_'+name+'.tsv')]
 table(files[0],rows)
 done(tag,files,data=proof,axis=HISTORY,metrics=len(rows),elapsed=time.time()-first,
  sources={k:sha(Path(__file__).with_name(k))for k in ('slot_compare18.py','slot_utility18.py','rank_value_policy18.py','rank_value_assess18.py','metric_light18.py')})
if __name__=='__main__':
 assert SCOPE=='publication'and LOCAL
 p=argparse.ArgumentParser();p.add_argument('--version',choices=['clock','tree'],default='clock');args=p.parse_args()
 for name in LATE:assessments(name,args.version)
