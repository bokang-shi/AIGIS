"""Time-forward evidence. Reconstruct event ranking independently from PBS outputs.

An event is first *observed* eligible assay support. A receptor absent from
an observation window is not a measured weak molecule-protein pair.
"""
from metric_light18 import *
from collections import defaultdict
DEST=['2015_12','2017_12','2019_11','2021_04','2023_05']
TASKS=['event','active']
K=(10,50,184,500,1000)
ARMS=['density_combined','relations_combined','biology_combined','closed_combined','linked_combined',
      'change_combined','recent_combined','count_reference','count_annotation','link_ChEMBL','closed_shuffle','linked_shuffle']
def load_estimate(date,task):
 root=R/'remote';key=date+'_'+task
 j=root/'publication/journal'/('time_estimate_'+key+'.json')
 rec=load(j);pin=load(Path(__file__).with_name('time_inputs18.json'))
 assert rec['code']==sha(Path(__file__).with_name('time_model18.py'))
 assert set(rec['inputs'])==set([date]+rec['trained'])
 assert all(int(v[:4])+2<=int(date[:4])for v in rec['trained'])
 for k,h in rec['inputs'].items():assert h==pin[k]
 file='publication/results/timeline/forecast_'+key+'.npz'
 assert sha(root/file)==rec['files'][file]
 p=read(root/file)
 idx=J/('time_feature_'+date+'.json');assert sha(idx)==pin[date]
 [(rel,check)]=load(idx)['files'].items()
 f=R/rel;assert sha(f)==check
 raw=read(f,'event','active','risk','covered','non_imputed','axis')
 assert str(raw['axis'])==str(p['source'])==rec['axis']
 assert np.array_equal(p['risk'],raw['risk']) and np.array_equal(p['profile'],raw['covered'])
 assert all(p[k].shape==(20429,) for k in ARMS)
 return p,raw,dict(job=rec['job'],release=rec['release'],manifest=sha(j),forecast=rec['files'][file],labels=check)
def sort(s,mask):
 ids=np.flatnonzero(mask);ordered=ids[np.argsort(-s[ids],kind='stable')]
 rank=np.full(len(s),len(s)+1,'i4');rank[ordered]=np.arange(1,len(ids)+1)
 return ordered,rank
def measures(s,risk,y):
 order,r=sort(s,risk);pos=np.flatnonzero(y)
 assert len(pos)>0 and risk[pos].all()and np.isfinite(s).all()
 v=y[order].astype(int);w=s[order]
 end=np.flatnonzero(np.r_[w[1:]!=w[:-1],True])+1
 m=np.diff(np.r_[0,end]);g=np.diff(np.r_[0,v.cumsum()[end-1]])
 ap=(g/len(pos)*(g.cumsum()/end)).sum()
 non=m-g;auc=((non.sum()-non.cumsum()+.5*non)*g).sum()/(len(pos)*non.sum())
 out=dict(roc=auc,ap=ap,events=len(pos),n=len(order),median=np.median(r[pos]))
 for k in K:
  e=w[k-1];ties=w==e
  out['hits'+str(k)]=int(v[:k].sum())
  out['expected_hits'+str(k)]=v[w>e].sum()+v[ties].mean()*(k-int((w>e).sum()))
 return out,r
def summarize(delta,tag):
 ix=np.flatnonzero((delta[0]>0));n=len(ix);mass=delta[0][ix];val=delta[1][ix]
 rng=np.random.default_rng(72831);u=rng.integers(n,size=(3999,n))
 bootstrap=val[u].sum(1)/mass[u].sum(1)
 lo,hi=np.quantile(bootstrap,[.025,.975])
 return dict(tag,unique=n,appearances=mass.sum(),estimate=val.sum()/mass.sum(),lo=lo,hi=hi,
  wins=(val>0).sum(),losses=(val<0).sum(),unit='protein')
def run():
 tag='time_proof'
 if (J/(tag+'.json')).is_file():verified(tag);return
 assert LOCAL and SCOPE=='publication'
 d,keep,ix=panel('offaxis')
 q,t,y=(d[k][keep]for k in ('q','t','y'))
 raw=verified('structure_nomination_history',False)
 fn=O/'spatial/historical.npz'
 assert raw['files'][str(fn.relative_to(R))]==sha(fn)
 profiles=read(fn,'cover_standard_mean','site_mean','known')
 known=read(A/'date/deploy/common.npz','group')['group']==2
 assert not known[t].any() and np.array_equal(known,profiles['known'])
 active=np.bincount(t[y==1],minlength=len(known));weak=np.bincount(t[y==0],minlength=len(known))
 assert active.sum()==1977 and weak.sum()==740
 axis=common_axis(A/'full')['acc'];rank_table=[];rows=[];gains={};effects=[];sources={}
 for date in DEST:
  for task in TASKS:
   x,target,proof=load_estimate(date,task);sources[date+'_'+task]=proof
   historical=date!=DEST[-1];risk=x['risk'];methods=ARMS.copy()
   if historical:
    truth=target[task];cohort='earlier'
    vfile=R/'remote/publication/reports/timeline'/(date+'_'+task+'.tsv')
    validate={v['method']:v for v in csv.DictReader(vfile.open(encoding='utf8'),delimiter='\t')}
   else:
    assert np.array_equal(risk,~known)
    truth=(active>0)if task=='active'else ((active+weak)>0)
    cohort='screened'
    x.update({k:profiles[k]for k in ['cover_standard_mean','site_mean']})
    methods+=['cover_standard_mean','site_mean']
   ranks={}
   for method in methods:
    values,r=measures(x[method],risk,truth)
    line=dict(window=date,period=cohort,task=task,method=method,profiled=int((truth&x['profile']).sum()),**values)
    if historical:
     for k,a in values.items():np.testing.assert_allclose(a,float(validate[method][k]),atol=1e-7,rtol=1e-6)
    else:
     for k in K:
      line['captured_active_'+str(k)]=active[r<=k].sum()
      line['captured_weak_'+str(k)]=weak[r<=k].sum()
     for z in np.flatnonzero((active+weak)>0):
      rank_table.append(dict(task=task,method=method,acc=axis[z],row=z,rank=r[z],covered=int(x['profile'][z]),
        active=active[z],weak=weak[z],priority=x[method][z]))
    rows.append(line);ranks[method]=r
   for m,compare in [('closed_combined','count_reference'),('closed_combined','density_combined'),
       ('closed_combined','closed_shuffle'),('linked_combined','closed_combined'),('biology_combined','density_combined')]:
    for k in [10,184,500]:
     key=(task,cohort,m,compare,k)
     if key not in gains:gains[key]=np.zeros((2,len(risk)),dtype='i4')
     gains[key][0]+=truth
     gains[key][1]+=truth*((ranks[m]<=k).astype(int)-(ranks[compare]<=k).astype(int))
 for (task,cohort,m,b,k),v in gains.items():
  effects.append(summarize(v,dict(period=cohort,task=task,method=m,control=b,k=k)))
 files=[];dest=F/'timeline'
 for k,v in [('time_by_window',rows),('time_by_receptor',rank_table),('time_contrasts',effects)]:
  f=dest/(k+'.tsv');table(f,v);files.append(f)
 summary=[]
 for period in ['earlier','screened']:
  for task in TASKS:
   for m in dict.fromkeys(row['method']for row in rows):
    select=[a for a in rows if a['period']==period and a['task']==task and a['method']==m]
    if not select:continue
    n=sum(a['n']for a in select);e=sum(a['events']for a in select)
    row=dict(period=period,task=task,method=m,windows=len(select),receptor_windows=n,events=e,
       mean_ap=np.mean([a['ap']for a in select]),mean_auc=np.mean([a['roc']for a in select]))
    for k in K:
     hits=sum(a['hits'+str(k)]for a in select)
     null=sum(k*a['events']/a['n']for a in select)
     row['hits'+str(k)]=hits;row['enrichment'+str(k)]=hits/null
    summary.append(row)
    if m in ('closed_combined','count_reference','linked_combined'):stamp(period,task,m,'at 184',row['hits184'],e,'AP',round(row['mean_ap'],4))
 f=dest/'time_summary.tsv';table(f,summary);files.append(f)
 done(tag,files,source=sha(Path(__file__)),forecasts=sources,panels=LATE['offaxis'],
  coverage=sha(fn),warning='Events represent subsequent measurement or active support. Absence is missing data, not measured inactivity.')
if __name__=='__main__':run()
