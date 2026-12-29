"""Evaluate preissued responses on the fixed approval comparison, with matched scores."""
from response_design19 import *
import atlas_diagnostic19 as diag
import atlas_grade19 as grade
from scipy.special import log_expit,logsumexp
import argparse
STUDY=DEST/'fits';MODEL=A/'phase19_2026-12-26/models/approved01'
CALLED=['threshold','quantitative','crossed','biology','reassigned','decoy','sequence','strict']
DIAGNOSTIC='91c285b992f3202fe142a8ab0d13b23190dbd0d2a2da00e4550481565b0aae68'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def load_inputs():
 f=M/'atlas';h=f/'primary.json'
 rec=read(f/'signed.json')
 assert sha(f/'signed.json')==diag.SEALED and sha(h)==rec['files']['primary.json']
 original=read(h)
 assert original['forecast']==diag.SCORES and sha(f/'join.npz')==FILES[f/'join.npz']
 with np.load(f/'join.npz')as v:q=v['query'];t=v['target'];acc=v['accession']
 np.testing.assert_array_equal(q,original['q'])
 np.testing.assert_array_equal(t,np.setdiff1d(np.arange(2611),original['removed']))
 with (M/'matched.tsv').open(encoding='utf-8-sig')as h:entries=list(csv.DictReader(h,delimiter='\t'))
 assert len(entries)==779
 master=np.array([int(row['qx'])for row in entries if int(row['multiplicity'])==1])
 assert master.shape==(593,)
 indices=master[q];drugs=np.array([int(entries[j]['q']) for j in indices])
 query=np.load(D/'queries.npz')
 np.testing.assert_array_equal(query['key'][drugs].astype(str),np.array([entries[j]['key'] for j in indices]))
 assert sha(M/'common.npz')=='323b6c2e7b291f51ea06d179decbb8ca6a984f157a4c26b461e8f31837d4e4c0'
 with np.load(M/'common.npz')as ref:
  models={k:ref[k][np.ix_(indices,t)].astype('d')for k in ['aigis_D','ppb3_refit','caster','dense_D']}
 a=diag.strata(HERE/'atlas_panel.json',q,t)
 assert a['y'].shape==(573,T)and int(np.sum((a['y']&1).sum(1)>0))==444
 summary=f/'endpoints/summary.json';m=read(summary)
 assert sha(summary)==DIAGNOSTIC and m['archive']==diag.SCORES and m['evaluation']==diag.SEALED
 assert m['program']==sha(HERE/'atlas_diagnostic19.py')
 for k,v in m['files'].items():assert sha(summary.parent/k)==v
 external=read(summary.parent/'scores.json')
 return a,drugs,models,external
def load_model(arm,seed,q):
 name=f'{arm}_{seed}';p=STUDY/name;f=p/'signed.json';s=read(f)
 cfg=s['spec']
 assert cfg['model']==arm and cfg['seed']==seed and cfg['strict']==(arm=='strict')
 assert cfg['training']==KEY and cfg['axis']==AXES and not s['outcomes_read']
 assert len(s['history'])==24 and cfg['schedule']==[6,12,18,24]and list(map(int,s['models']))!=[]
 assert sorted(map(int,s['models']))==cfg['schedule']
 # Check each archived program hash and its portable export, including path-only changes.
 portable={'response_source19.py': ('7f9d0012210d6dfd965ff6609a0a846e4590183ef8f149e9440dd6845d929a2b', 'f48a5952f822f4f495380f4c44473612c2322b5725a817841b7853a6d42c6bf4'), 'response_design19.py': ('d8fa5c6cd9c3cafd5d6af9c8ff4c540c65730348e3e9c7f56e1f35f9329e823c', '3d44f215cbdda2281d71a95a7586093a6596a7f08d926d26703967952182498f')}
 for k,h in cfg['design'].items():
  before,after=portable.get(k,(h,h))
  assert before==h and sha(HERE/k)==after,k
 for k,m in s['models'].items():
  assert m['singleton']<.002 and sha(MODEL/name/f'e{k}.pt')==m['sha']
 assert sha(p/'forecast.npz')==s['prediction']
 with np.load(p/'forecast.npz')as vals:
  np.testing.assert_array_equal(vals['q'],q);np.testing.assert_array_equal(vals['t'],axis())
  assert list(vals['columns'][3:7])==CODES
  x=vals['scores'];support=vals['support']
  assert x.shape==(573,11,T)and np.isfinite(x).all()and np.min(x[:,7:])>.125
  assert hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()==s['forecast_sha']
 return x,support,dict(name=name,signed=sha(f),forecast=s['prediction'],seconds=s['elapsed'],count=len(s['history']))
def nominators(observed,retained,mu,sigma,historical):
 cond=log_expit((mu-.5)/sigma)
 loc=mu.mean(axis=1,dtype='d')
 def ranked(width):
  # Only historical membership supplies candidate identities. The endpoint locations
  # have no access to the actual assayed set.
  candidates=np.argsort(-historical,axis=1,kind='stable')[:,:width]
  out=np.full(historical.shape,-np.inf)
  rank=np.arange(width)[None,:]
  value=-rank+2.5*np.tanh(np.take_along_axis(loc,candidates,axis=1))
  np.put_along_axis(out,candidates,value,axis=1)
  # Full order retains the original tail for evaluation at any requested K.
  order=np.argsort(-historical,axis=1,kind='stable');back=np.argsort(order,axis=1)
  return np.where(back>=width,-4.-back,out)
 return dict(mean=loc,active=retained,enrollment=observed,integrated=observed+logsumexp(cond,axis=1)-np.log(4.),
  preserve=ranked(10),admit=ranked(25))
def trace(name,x,a,base=None):
 y=a['y'];r=(y&1).sum(1);selected=r>0
 bits,stats=grade.unit(x,y)
 output=[row for row in grade.curve(name,bits,stats,y)if row['k']in (1,5,10,20)]
 row=next(k for k in output if k['k']==10)
 h=bits[:,:10]&1
 ap=((h*h.cumsum(1))/np.arange(1,11)).sum(1)[selected]/r[selected]
 assert abs(ap.mean()-row['map'])<1.e-10
 if base is None:base=(bits,ap)
 delta=ap-base[1];radius=diag.error(delta,a['group'][selected])
 other=dict(method=name,ap=float(ap.mean()),delta=float(delta.mean()),lo=float(delta.mean()-radius),
  hi=float(delta.mean()+radius),better=int((delta>0).sum()),worse=int((delta<0).sum()),gain=row['found']-int((base[0][:,:10]&1).sum()),
  weak=row['weak']-int(((base[0][:,:10]&4)>0).sum()),strong=row['strong']-int(((base[0][:,:10]&2)>0).sum()))
 if name.endswith('__preserve'):assert other['gain']==other['strong']==other['weak']==0
 return output,other,(bits,ap)
def detail(a,models,external,arms):
 signs,rect,memo=diag.run(a,models,dict(aigis_D=.7689383693,ppb3_refit=.7625975393))
 differences=[]
 for key,values in memo.items():
  digest,opponents=external['groups'][key]
  assert digest==values['d']
  size=values['n'];clusters=values['g']
  linear={k:x/(2.*size)for k,x in zip(values['keys'],values['successes'].T)}
  rates={k:np.array(x)/(2.*size)for k,x in zip(external['models'],opponents)}
  assert all(0<=v.min()<=v.max()<=1 for v in rates.values())
  if key=='query_mixed':assert len(size)==168 and abs(rates['avg_ic50'].mean()-.8357952906)<1.e-8
  lane=next((k for k in ['Kd','Ki','IC50']if key.endswith('_'+k)),'mean')
  opponent='avg_'+(lane.lower()if lane!='mean'else 'ic50')
  controls=['aigis_D','ppb3_refit','caster',opponent,*[j+'__'+lane for j in arms if j!='strict']]
  for name in [k+'__'+lane for k in arms]+['aigis_D']:
   x=linear[name]
   for ctrl in controls:
    if name==ctrl:continue
    u=linear[ctrl] if ctrl in linear else rates[ctrl]
    assert x.shape==u.shape==size.shape
    d=x-u;rad=diag.error(d,clusters)
    differences.append(dict(task=key,method=name,control=ctrl,n=len(size),contrasts=int(size.sum()),clusters=len(np.unique(clusters)),score=x.mean(),
      reference=u.mean(),delta=d.mean(),lo=d.mean()-rad,hi=d.mean()+rad,wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum())))
 return signs,rect,differences
def run(arms,seeds):
 a,q,original,external=load_inputs()
 i=a['i'];j=a['j'];evidence={};retrieval=[];paired=[]
 choices={k:v[i,j]for k,v in original.items()}
 def performance(name,x,previous=None):
  stats,comparison,obs=trace(name,x,a,previous);retrieval.extend(stats);paired.append(comparison)
  if name=='aigis_D':assert abs(comparison['ap']-.367893)<2.e-6
  return obs
 prior=performance('aigis_D',original['aigis_D'])
 for k,x in original.items():
  if k!='aigis_D':performance(k,x,prior)
 for arm in arms:
  values=[];coverage=[]
  for seed in seeds:
   score,support,r=load_model(arm,seed,q);values.append(score);coverage.append(support);evidence[r['name']]=r
  x=np.mean(values,0,dtype='f');del score,values
  mu=x[:,3:7];sigma=x[:,7:]
  key=arm+'__'
  for k,value in nominators(x[:,0],x[:,1],mu,sigma,original['aigis_D']).items():
   if k not in ('preserve','admit'):choices[key+k]=value[i,j]
   performance(key+k,value,prior)
  choices[key+'shared']=x[i,2,j]
  for b,title in enumerate(CODES):
   choices[key+title]=mu[i,b,j]
   choices[key+title+'_odds']=(mu[i,b,j]-.5)/sigma[i,b,j]
  del x,mu,sigma
 signs,rect,diffs=detail(a,choices,external,arms)
 if not arms:
  print('CONFIRMED',len(retrieval),len(signs),len(rect),len(diffs),flush=True);return
 for r in diffs:
  if r['task']in ('query_mixed','query_IC50','query_Kd','query_Ki')and r['control'].startswith('avg_'):
   print(r['task'],r['method'],r['n'],*[round(r[k],5)for k in ['score','delta','lo','hi']],flush=True)
 dest=DEST/('report_'+'_'.join(map(str,seeds))+'_'+'_'.join(arms));dest.mkdir(parents=True,exist_ok=True)
 files={}
 for name,rows in zip(['retrieval','removal','absolute','reversals','matched'],[retrieval,paired,signs,rect,diffs]):
  p=dest/(name+'.tsv');grade.put(p,grade.table(rows));files[p.name]=sha(p)
 note(dest/'verified.json',dict(files=files,fits=evidence,program=sha(Path(__file__)),design=sha(HERE/'RESPONSE_RETRIEVAL.md'),
    prior=DIAGNOSTIC,group=diag.AUX,inputs=KEY,control='Matched public score indices. Additional historical dose measurements. Repeated development observations.'))
 say('SIGNED',sha(dest/'verified.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--arms',default='none');p.add_argument('--seeds',default='731921')
 args=p.parse_args()
 with threadpool_limits(limits=2):run([]if args.arms=='none'else args.arms.split(','),list(map(int,args.seeds.split(','))))
