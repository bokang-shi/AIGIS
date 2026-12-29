"""Within-placement transfer experiment, prespecified study weighting and identity controls."""
from lexical_assess18 import *
import semantic_policy18 as policy
import itertools
SEEDS5=[912372,18324,343671,551203,612325]
MODES5=['balanced','weighted_sequence','weighted_wrong','weighted_articles','weighted_no_sign','weighted_direct']
MARKET='cb36202e7120cff2bc50ba8a694a73c8a3e12aea0a532d7f7fbfb4cd1b964fb2'
def panel(k):
 f=R/'publication/results/market/selected.npz';assert sha(f)==MARKET
 m=read(f);b=m['arm']==(k=='offaxis')
 ix,bank,d,risk,masks,axis=audit.metadata(k,np.arange(read(I/'evaluation'/(k+'.npz'),'scaffold_group')['scaffold_group'].size))
 wanted=m['origin'][b]
 # The original identity filter removes 300 of 2,951 unfamiliar inputs.
 # Its pair mask was applied upstream, but orders still have raw rows.
 keep=np.flatnonzero(np.isin(ix,wanted))
 np.testing.assert_array_equal(ix[keep],wanted)
 np.testing.assert_array_equal(np.unique(d['q']),keep)
 d['q']=np.searchsorted(keep,d['q'])
 for field in ('block','scaffold'):d[field]=d[field][keep]
 ix=ix[keep]
 for name in list(bank):
  bank[name]=bank[name][keep]
  np.testing.assert_array_equal(m[name][b],bank[name])
  bank[name+'_conditional']=m[name+'_conditional'][b]
 return ix,bank,d,risk,masks,axis
def permutation(i,seed):
 # Rotate an independent order of query IDs. No molecule receives its
 # own factors, no target labels or group sizes enter the control.
 ix=np.random.default_rng(seed).permutation(len(i))
 p=np.empty(len(i),int);p[ix]=np.roll(ix,1)
 return i[p]
def factors(k,name,seed):
 z=receipt(k,name,seed)
 if name=='weighted_no_sign':
  # This control bypasses the logit on every model forward. The internal
  # factors still exist for tensor compatibility. Do not reintroduce them.
  z['scale'][1]=0.;z['offset'].fill(0.);z['bias'].fill(0.)
 assert np.array_equal(z['origin'],np.arange(len(z['molecule'])))
 return z
def evidence_record(k,name,seed):
 f=J/('lexical_'+k+'_'+name+'_'+str(seed)+'.json')
 note=load(f);g=J/('lexicon_after_'+name+'_'+str(seed)+'.json')
 assert sha(g)==note['weights']
 meta=load(g)
 assert meta['model']==name and meta['seed']==seed and meta['epochs']==16
 assert max(v['last']for v in meta['history'].values())==2023
 return dict(model=name,seed=seed,fit=sha(g),output=sha(f),parity=note['parity'])
def pocket(z,ix,ids,risk):
 i,j=np.where(risk[ids])
 raw=policy.raw(z,ix[i],ids[i,j])
 x=np.zeros((len(ix),10,2),'f')
 x[i,j,0]=raw[:,0];x[i,j,1]=-np.logaddexp(0.,-raw[:,1])
 return x
def grouped(q,t,y,d,axis,base,new):
 # Report ranks and recovered status for every measured receptor.
 seen,now=[np.where((o[q]==t[:,None]).any(1),(o[q]==t[:,None]).argmax(1)+1,0)for o in (base,new)]
 for j in np.unique(t):
  mask=t==j;act=mask&(y==1);weak=mask&(y==0)
  rr=lambda a:np.where(a>0,1./a.clip(1),0.)
  gain=float((rr(now[act])-rr(seen[act])).mean())if act.any()else None
  yield dict(receptor=axis[j],blocks=len(set(d['block'][q[mask]])),active=int(act.sum()),weak=int(weak.sum()),
    hits=int((seen[act]>0).sum()),weak_hits=int((seen[weak]>0).sum()),first_before=int((seen[act]==1).sum()),
    first_after=int((now[act]==1).sum()),weak_first_before=int((seen[weak]==1).sum()),
    weak_first_after=int((now[weak]==1).sum()),delta_pair_mrr=gain)
def run(k,tag,modes,seeds,probe=False):
 name='align_contrast_'+tag+'_'+k
 if not probe and (J/(name+'.json')).is_file():verified(name);return
 ix,bank,d,risk,masks,axis=panel(k)
 assert np.isin(risk[d['t']],k=='offaxis').all()
 titles=['all']+([x for x in masks if x!='all']if k=='offaxis'else [])
 q,t,y=[d[s]for s in ['q','t','y']]
 stats=[];units=[];checks=[];proof=[];out={'origin':ix};pairs=[];case={};removed=[];direct=[]
 def add(base,label,method,seed,new,subgroups=False):
  before=bank[base];supported=~risk[before]
  np.testing.assert_array_equal(new[supported],before[supported])
  np.testing.assert_array_equal(np.sort(new,axis=1),np.sort(before,axis=1))
  rowkey=dict(panel=k,anchor=base,model=label,channel=method,seed=seed)
  full_fields=dict(altered=int((new!=before).any(1).sum()),positions=int((new!=before).sum()))
  groups=titles if subgroups else ['all']
  for group in groups:
   mask=masks[group]
   s,ap,valid=performance(d,mask,new)
   if label=='archive':case[base,group]=(ap,valid,s)
   pa,v,a=case[base,group]
   assert np.array_equal(v,valid)and s['active_hits']==a['active_hits']and s['weak_hits']==a['weak_hits']
   delta=ap[valid]-pa[valid]
   n,lo,hi,worst=la.ci(d['block'][valid],delta) if k=='offaxis'else (len(np.unique(d['block'][valid])),0.,0.,0.)
   if k=='supported_late':assert not np.any(delta)
   first=(new[q,0]==t);prior=(before[q,0]==t)
   row=dict(**rowkey,**full_fields,group=group,**s,delta=delta.mean(),blocks=n,lo=lo,hi=hi,omit_min=worst,
     active_first=int((first&mask&(y==1)).sum()),weak_first=int((first&mask&(y==0)).sum()),
     active_first_change=int((first&mask&(y==1)).sum()-(prior&mask&(y==1)).sum()),
     weak_first_change=int((first&mask&(y==0)).sum()-(prior&mask&(y==0)).sum()))
   stats.append(row)
   if group=='all':
    pairs.append((rowkey,ap[valid]))
    if subgroups and k=='offaxis':
     units.extend(dict(**rowkey,**z)for z in grouped(q,t,y,d,axis,before,new))
     if seed=='mean'and method=='combined':
      for j in np.unique(t[y==1]):
       present=np.ones(len(ix),bool);present[q[t==j]]=False;good=present&valid
       removed.append(dict(**rowkey,excluded=axis[j],remaining=int(good.sum()),delta=(ap-pa)[good].mean(),
                    map10=ap[good].mean(),baseline=pa[good].mean()))
  if seed=='mean'and method=='combined':
   out[base+'__'+label]=new.astype('i2')
 for base,anchor in bank.items():add(base,'archive','original',0,anchor,True)
 for mode in modes:
  x={key:np.zeros((*v.shape,2),'d')for key,v in bank.items()}
  controls={key:np.zeros((4,*v.shape),'d')for key,v in bank.items()}if k=='offaxis'and mode=='balanced'else {}
  allscores=[]
  for seed in seeds:
   z=factors(k,mode,seed);proof.append(evidence_record(k,mode,seed))
   assert np.array_equal(z['origin'][ix],ix)
   if k=='offaxis':
    vals=policy.raw(z,ix[q],t);allscores.append(vals)
    if seed==seeds[0]:np.testing.assert_array_equal(vals,infer(z,ix[q],t))
   for key,base in bank.items():
    vec=pocket(z,ix,base,risk)
    x[key]+=vec
    if k=='offaxis'and mode=='balanced':
     for j in range(4):controls[key][j]+=policy.evidence(z,permutation(ix,731829+j*4397),base,risk)
    new=policy.rank(base,risk,vec.sum(2))
    if k=='offaxis':
     assert np.array_equal(new,reorder(base,mode,z,ix,risk))
     assert np.array_equal(new,policy.predict([z],ix,base,risk))
     subset=np.array([9,1,5,4,0,9,len(ix)-1],int)
     assert np.array_equal(new[subset],policy.predict([z],ix[subset],base[subset],risk))
     assert np.array_equal(new[[1]],policy.predict([z],ix[[1]],base[[1]],risk))
     add(key,mode,'combined',seed,new,True)
    del vec,new
   del z
  for key,base in bank.items():
   info=x[key]/len(seeds)
   add(key,mode,'combined','mean',policy.rank(base,risk,info.sum(2)),True)
   if k=='offaxis':
    add(key,mode,'event','mean',policy.rank(base,risk,info[:,:,0]))
    add(key,mode,'sign','mean',policy.rank(base,risk,info[:,:,1]))
    if mode=='balanced':
     for j,c in enumerate(controls[key]):add(key,mode,'reassigned'+str(j),'mean',policy.rank(base,risk,c/len(seeds)),True)
     inert=policy.rank(base,risk,controls[key].mean(0)/len(seeds))
     add(key,mode,'reassigned_mean','mean',inert,True)
  if allscores:
   scores=np.stack(allscores).astype('d')
   rows=[('event',scores[:,:,0]),('sign',scores[:,:,1]),('combined',scores[:,:,0]-np.logaddexp(0.,-scores[:,:,1]))]
   for field,raw in rows:
    if field=='sign'and mode.endswith('no_sign'):continue
    for seed,vals in zip([*seeds,'mean'],[*raw,raw.mean(0)]):
     distinct,a=la.macro(vals,y,t);nq,b=la.macro(vals,y,q)
     direct.append(dict(panel=k,model=mode,seed=seed,channel=field,n=len(y),auc=la.auc(vals,y),proteins=distinct,
                      within_protein=a,queries=nq,within_query=b))
 if k=='offaxis':
  for meta,ap in pairs:
   if meta['seed']!='mean'or meta['channel']!='combined'or meta['model']!='balanced':continue
   for comp,p in pairs:
    if comp['anchor']!=meta['anchor']or comp==meta or comp['seed']!='mean':continue
    if comp['model']!='balanced'and comp['channel']!='combined':continue
    diff=ap-p;n,lo,hi,worst=la.ci(d['block'][case[meta['anchor'],'all'][1]],diff)
    checks.append(dict(**meta,against=comp['model'],comparison=comp['channel'],blocks=n,delta=diff.mean(),lo=lo,hi=hi,omit_min=worst))
 values=dict(metrics=stats,receivers=units,contrasts=checks,exclude=removed,provenance=proof,discrimination=direct)
 if probe:return values
 root=F/'semantics'/tag/k;files=[]
 for label,data in values.items():
  if not data:continue
  path=root/(label+'.tsv');table(path,data);files.append(path)
 f=O/'semantics'/tag/(k+'.npz');save(f,**out);files.append(f)
 done(name,files,models=modes,seeds=seeds,market=MARKET,program=sha(Path(__file__)),policy=sha(Path(policy.__file__)),positions=len(ix)*10*len(bank))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',default=['balanced'],choices=MODES5)
 p.add_argument('--panels',nargs='+',default=['offaxis','supported_late'])
 p.add_argument('--seeds',nargs='+',type=int,default=SEEDS5);p.add_argument('--tag',required=True)
 a=p.parse_args();assert SCOPE=='publication'and LOCAL
 for k in a.panels:run(k,a.tag,a.modes,a.seeds)
