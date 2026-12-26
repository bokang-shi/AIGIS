"""Paired raw evidence readouts on sealed original-catalogue predictions.

No fitting or predictor reranking. The historical paper-retrieval question
is distinct from the final drug-target task. AUROCs are reported only for
measured activity labels. Unknown associations are not biological negatives.
"""
from rank_functions18 import *
from series_paths18 import digest
from scipy.special import logit
REMOTE=REPORT if ON_CX3 else OUT.parent/'remote/reports/fixed'
KIND={
 'project':dict(routes=('mean','focused','observed','reassigned','scaffold'),
      roles=('vote','specificity','context','weighted'),primary='context',experiments=(
       ('observed','reassigned'),('observed','focused'),('observed','mean'),('scaffold','observed'),('focused','mean'))),
 'assignment':dict(routes=('random','near','paper','direct','blend','linear'),
      roles=('reported','active','conditional','specialized'),primary='active',experiments=(
       ('near','random'),('paper','random'),('direct','random'),('blend','random'),('random','linear'))),
 'stereo':dict(routes=('graph','geometry','permuted'),
      roles=('reported','active','conditional','balanced','context','selective'),primary='balanced',experiments=(
       ('geometry','graph'),('geometry','permuted'),('permuted','graph')))}
def confirm(file,rec):
 assert sha(file)==rec['files'][file.name],str(file)
 return file
def material(kind,spec):
 folder=OUT/kind;file=REMOTE/(kind+'_attach.json');report=REMOTE/(kind+'_measured.json')
 rec=json.loads(file.read_text());config=rec['configuration']
 assert config['file']==sha(HERE/(kind+'_attach18.py'))
 assert config['scope']=='original_only'and config['labels']==0
 v=read(confirm(folder/'raw.npz',rec));s=read(confirm(folder/'supplement.npz',rec))
 verify=json.loads(report.read_text());assert verify['parent']==sha(file)and verify['bank']==sha(BANK/'bank_later.npz')
 r=read(confirm(folder/'analysis/measured_only.npz',verify));assert verify['total']==len(r['q'])
 assert tuple(v.get('views',v.get('models')))==spec['routes']
 assert tuple(v.get('roles',v.get('methods')))==spec['roles']
 mask=s['present']if kind=='stereo'else np.ones(N,bool)
 if kind=='stereo':
  np.testing.assert_array_equal(v['query'],np.flatnonzero(mask))
  assert mask.sum()==17651
  assert config['models']==[sha(REMOTE/f'stereo_train_{key}.json')for key in spec['routes']]
 if kind=='project':
  for route,pin in config['worker'].items():
   path=REMOTE/('project_binary.json'if route=='binary'else f'project_fit_{route}.json')
   assert sha(path)==pin
 if kind=='assignment':
  assert config['workers']==[sha(REMOTE/f'assignment_fit_{k}.json')for k in range(8)]
 assert v['top'].shape==(int(mask.sum()),len(spec['routes']),len(spec['roles']),10)
 assert np.isfinite(r['values']).all()and len(r['q'])==len(r['t'])
 return v,s,r,mask,dict(attachment=sha(file),measured=sha(report),raw=rec['files'],packet=verify['files'])
def diagnostic_papers(v,spec):
 eligible=v['available'];d=v['doc'];hit=v['matched']
 assert hit.shape==(16027,len(spec['routes']),32)
 assert d.min()>=0 and not hit[~eligible].any()
 rank=np.where(hit.any(2),1./(1.+np.argmax(hit,axis=2)),0.)
 outcomes={'top1':hit[:,:,0].astype('d'),'top10':hit[:,:,:10].any(2).astype('d'),'top32':hit.any(2).astype('d'),'mrr32':rank}
 scopes=dict(eligible=eligible,source_c=eligible&(d<19053),source_p23=eligible&(d>=19053),all=np.ones(len(d),bool))
 effect=[]
 for label,inside in scopes.items():
  i=np.flatnonzero(inside);docs,g,n=np.unique(d[i],return_counts=True,return_inverse=True);g=g.ravel()
  assert len(i)>1 and len(docs)>1
  for key,m in outcomes.items():
   for left,right in spec['experiments']:
    x=m[i,spec['routes'].index(left)];y=m[i,spec['routes'].index(right)]
    for unit in ('molecule','paper'):
     if unit=='paper':
      x=np.bincount(g,weights=x)/n;y=np.bincount(g,weights=y)/n
     val,lo,hi=ci(x-y,g if unit=='molecule'else docs)
     effect.append(dict(scope=label,metric=key,unit=unit,model=left,reference=right,queries=len(i),papers=len(docs),
        estimate=x.mean(),control=y.mean(),delta=val,low=lo,high=hi))
 return effect
def spatial_scope(covered):
 assert ON_CX3
 root=MODELS/'stereo';on=np.zeros(N,bool);marked=np.zeros(N,bool)
 for i in range(12):
  rec=json.loads((REPORT/f'stereo_pack_{i}.json').read_text())
  src=read(confirm(root/f'chemistry_{i}.npz',rec),'address','node');ok=src['address']>=481044
  ix=src['address'][ok]-481044
  assert not on[ix].any()and np.unique(ix).size==len(ix)
  on[ix]=True;marked[ix]=(src['node'][ok,:,8]>1).any(1)
 np.testing.assert_array_equal(on,covered)
 meta=json.loads((REPORT/'spatial_basis.json').read_text());axis=read(confirm(MODELS/'spatial/axes.npz',meta),'ids','summary','count','atoms')
 use=axis['ids']>=481044;np.testing.assert_array_equal(axis['ids'][use]-481044,np.flatnonzero(covered))
 f=axis['summary'][use,2];big=axis['atoms'][use];number=axis['count'][use]
 def expand(m):
  out=np.zeros(N,bool);out[covered]=m
  return out
 return dict(marked=marked,no_mark=covered&~marked,flexible=expand(f>=np.quantile(f,.75)),
     one_conformer=expand(number==1),three_conformers=expand(number==3),large=expand(big>=np.quantile(big,.75)))
def scopes(a,s,mask,kind):
 small=(a['signed'][:,a['sparse']]==1).any(1)
 no_hist=(a['signed'][:,s['support'].sum(1)==0]>0).any(1)
 result=dict(all=mask,distant=mask&(a['sim']<.5),novel=mask&(a['sim']<.35),sparse=mask&small,
      mixed=mask&(a['nw']>0)&(a['n']>0),poly=mask&(a['n']>1),no_history=mask&no_hist,
      kinase=mask&(a['signed'][:,a['family']=='Kinase']>0).any(1))
 if kind=='stereo':result.update(spatial_scope(mask))
 return {k:m for k,m in result.items()if (m&(a['n']>0)).sum()>5}
def rankings(a,v,s,mask,kind,spec,strata):
 validate(v['top'].reshape(-1,10),a['ok'])
 validate(s['extra'],a['ok'],pad=True)
 idx=np.flatnonzero(mask)
 scores={};out=[];changes=[]
 for i,h in enumerate(spec['routes']):
  for j,k in enumerate(spec['roles']):
   order=a['orig'].copy();order[idx]=v['top'][:,i,j]
   r=metrics(a,order)
   scores[h,k]=r
   pos=mask&(a['n']>0)
   row0=dict(model=h,policy=k,queries=int(mask.sum()),positive=int(pos.sum()),
       map10=r['map10'][pos].mean(),hit1=r['hit1'][pos].mean(),recall10=r['recall10'][pos].mean(),
       active=r['active'][mask].sum(),weak=r['weak'][mask].sum(),weak_first=r['weak1'][mask].sum())
   if 'fallback'in v:
    used=v['fallback'][:,i,j];sign=labels(a,order)[idx]
    row0.update(fallback=used.sum(),fallback_active=(sign[used]==1).sum(),fallback_weak=(sign[used]==-1).sum())
   out.append(row0)
 pairs=[]
 for h,g in spec['experiments']:
  for k in spec['roles']:pairs.append(((h,k),(g,k)))
 baseline='specificity'if kind=='project'else'active'if kind=='stereo'else'reported'
 for h in spec['routes']:
  pairs.append(((h,spec['primary']),(h,baseline)))
  if kind=='stereo':
   pairs.extend([((h,'context'),(h,'balanced')),((h,'selective'),(h,'balanced'))])
 for new,reference in pairs:
  views=strata if new[1]==spec['primary']else {'all':mask}
  for lab,keep in views.items():
   changes.append(difference(a,scores[new],scores[reference],'__'.join(new),'__'.join(reference),keep,lab))
 # Confirm that every metric denominator is identical across model arms.
 assert all(v0['positive']==(14115 if kind=='stereo'else 14632)for v0 in out)
 return out,changes
def signs(a,r,s,kind,spec,mask):
 q,t=r['q'],r['t']
 i,j=np.where(a['signed']!=0);m=mask[i]
 np.testing.assert_array_equal(i[m],q);np.testing.assert_array_equal(j[m],t)
 raw=r['values'].astype('d');current={}
 if kind=='project':
  assert np.min(raw)>=0 and np.max(raw)<=1
  x=logit(raw.clip(.0001,.9999))
  current={'conditional':x[:,:,0],'paper':x[:,:,1],'weighted':x[:,:,2]}
 elif kind=='stereo':
  measured,active,condition,grade,relative,peer=np.moveaxis(raw,-1,0)
  current={'conditional':condition,'direct_log_ratio':active-measured,'relative':relative,
     'grade':grade,'signed':condition+.33*grade+.43*relative}
 else:
  report,condition,signed,relative=np.moveaxis(raw,-1,0)
  current={'conditional':condition,'propensity':report,'signed':signed,'specialized':relative}
 combos=[];observed=a['signed'][q,t]==1
 for label,value in current.items():
  scores={name:value[:,i]for i,name in enumerate(spec['routes'])}
  pairs=list(spec['experiments'])
  if kind=='assignment'and label=='conditional':pairs=[('paper','random'),('blend','random'),('random','linear')]
  cohort={'all':np.ones(len(q),bool)}
  if label=='conditional':
   cohort.update(sparse=a['sparse'][t],kinase=a['family'][t]=='Kinase',distant=a['sim'][q]<.5,supported=s['support'][t].sum(1)>0)
  for scope,subset in cohort.items():
   tested=compare_predictions({n:v[subset]for n,v in scores.items()},pairs,observed[subset],q[subset],t[subset],a['groups'],scope)
   for item in tested:
    # Some estimates are ranks or regression scores. Their probabilistic
    # losses cannot be compared without an additional calibration stage.
    vl={k:v for k,v in item.items()if not k.startswith(('brier','logloss'))}
    combos.append(dict(task=label,**vl))
 return combos
def run(kind):
 spec=KIND[kind];v,s,r,mask,pins=material(kind,spec)
 a=bank();strata=scopes(a,s,mask,kind)
 raw,pairs=rankings(a,v,s,mask,kind,spec,strata)
 out=dict(scores=raw,paired=pairs,signs=signs(a,r,s,kind,spec,mask))
 if kind=='project':out['papers']=diagnostic_papers(v,spec)
 stem=kind+'_raw';files=[table(stem+'_'+key,rows)for key,rows in out.items()]
 done(stem,files,source=sha(Path(__file__)),analysis=sha(HERE/'rank_functions18.py'),inputs=pins,
     schema=spec,group='paired chemical group t intervals, historical paper clusters separately',
     cohort='Original development only. These raw retrieval variants are not the full Independent Prediction model.')
 log('raw scores',kind,sorted(raw,key=lambda row:-row['map10'])[:2])
if __name__=='__main__':
 for kind in sys.argv[1:]:run(kind)
