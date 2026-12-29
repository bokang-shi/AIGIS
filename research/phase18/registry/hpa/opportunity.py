"""First-report and first-active forecasting, using only dated target features."""
from atlas import *
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
TRIALS_PRIOR=('archive','atlas_only','coverage','tissue','location','context','swap1','swap2','swap3')
HOLD=2
RIDGE=.65
def blockswap(atlas,group,seed):
 # Exact availability, term counts, localization reliability and coarse expression category.
 a=atlas.attributes
 tags=a[:,:11].copy()
 cols=[tags,group[:,None].astype('f')]
 if hasattr(atlas,'cell_rna_valid'):
  cols.extend([atlas.tissue_rna_valid[:,None],atlas.cell_rna_valid[:,None]])
 strata=np.column_stack(cols).astype('f')
 _,idx=np.unique(strata,axis=0,return_inverse=True);idx=idx.ravel()
 order=np.lexsort((a[:,-1],idx))
 rng=np.random.default_rng(seed)
 perm=np.arange(N)
 for g in np.split(order,np.cumsum(np.bincount(idx))[:-1]):
  if len(g)<2:continue
  for b in np.array_split(g,max(1,len(g)//16)):
   v=rng.permutation(b);perm[v]=np.roll(v,1)
 check(np.array_equal(np.sort(perm),np.arange(N)) and np.array_equal(strata[perm],strata))
 return perm
def context_fields(d):
 a=opened(d)
 p,ref=moment(d)
 z=load(p,'x','features','covered','risk','axis')
 risk=z['risk']
 check(str(z['axis'])==AX and not ((a.mapping>=0)&~z['covered']).any())
 valid=z['covered']&risk
 use=np.array([not str(k).startswith('link_')for k in z['features']])
 names=z['features'][use]
 b=z['x'][:,use];check(b.shape[1]==179)
 # Transform within the dated catalogue, independent of future queries or measured outcomes.
 r=np.zeros_like(b,dtype='f')
 for j in range(0,b.shape[1],24):
  sl=slice(j,j+24)
  r[valid,sl]=2*(rankdata(b[valid,sl],axis=0)-.5)/valid.sum()-1.
 base=np.column_stack([r,z['covered'].astype('f')])
 rich=a.attributes.astype('f')
 known=(a.mapping>=0)&(rich[:,-1]>0)
 rich[known,-1]=(rankdata(rich[known,-1])-.5)/known.sum()
 tissue=(a.tissue>0).astype('f')
 compartment=a.compartment.astype('f')*a.confidence[:,None]
 swap=[blockswap(a,risk,81733+int(d[:4])+137*i)for i in range(3)]
 return NS(date=d,risk=risk,base=base,base_names=list(names)+['profile_present'],cov=rich,
    cov_names=list(a.attribute_names),tissue=tissue,tissue_names=list(a.tissue_names),
    compartment=compartment,compartment_names=list(a.compartment_names),swap=swap,
    proof=dict(dated=ref,atlas=sha(H/(d+'_atlas.json')),swaps=[digest(x)for x in swap],
        changed=[int(((p!=np.arange(N))&risk&((tissue.sum(1)+compartment.sum(1))>0)).sum())for p in swap]))
def outcome(d):
 check(d in HIST)
 p,ref=moment(d)
 r=load(p,'risk','event','active')
 check(not (r['active']&~r['event']).any()and not (r['event']&~r['risk']).any())
 return {k:r[k]for k in ('event','active')}
def aligned(fields):
 check(all(row.base_names==fields[0].base_names and row.cov_names==fields[0].cov_names for row in fields))
 # Never use a later date in the vocabulary. A label unseen at fit time has zero coefficient.
 def vocab(key):
  return sorted(set(k for a in fields[:-1]for k in getattr(a,key+'_names')))
 loc=vocab('compartment');tissue=vocab('tissue')
 order=fields[0].base_names+['coverage_'+k for k in fields[0].cov_names]+['marker_'+k for k in tissue]+['compartment_'+k for k in loc]
 n=len(fields[0].base_names);m=n+len(fields[0].cov_names);o=m+len(tissue)
 def matrix(a,key,vocab):
  u=getattr(a,key);v=getattr(a,key+'_names')
  x=np.zeros((N,len(vocab)),'f')
  for i,k in enumerate(vocab):
   if k in v:x[:,i]=u[:,v.index(k)]
  return x
 rows=[np.column_stack((a.base,a.cov,matrix(a,'tissue',tissue),matrix(a,'compartment',loc)))for a in fields]
 return NS(rows=rows,ends=(n,m,o),names=np.array(order))
def fit(history,last,labels,yname,prior):
 n,m,o=prior.ends
 train=history[:-1];a=history[-1]
 check(all(int(b.date[:4])+HOLD<=int(last[:4])for b in train))
 y=[labels[b.date][yname]for b in train]
 duplicate=np.maximum(1,np.sum(y,axis=0))
 rows=[np.flatnonzero(b.risk)for b in history]
 responses=np.concatenate([flag[who]for flag,who in zip(y,rows)]).astype('f8')
 weights=np.concatenate([np.where(flag[who],1./duplicate[who],1.)for flag,who in zip(y,rows)])
 # Average contribution of a unique positive receptor is one before the common regularizer.
 scale=(weights@responses)
 weight=weights/scale
 p=float((weight@responses)/weight.sum())
 matrix=np.concatenate([x[who]for x,who in zip(prior.rows,rows)])
 start=len(responses);current=rows[-1]
 mu=matrix[:start].mean(0,dtype='f8');sd=matrix[:start].std(0,dtype='f8').clip(min=.12)
 matrix-=mu.astype('f');matrix/=sd.astype('f');matrix.clip(-4,4,out=matrix)
 all_k=np.arange(len(mu))
 projection={};models={};quality={}
 for key in TRIALS_PRIOR:
  if key=='archive':index=all_k[:n]
  elif key=='atlas_only':index=all_k[n:]
  elif key=='coverage':index=all_k[:m]
  elif key=='tissue':index=all_k[:o]
  elif key=='location':index=np.r_[all_k[:m],all_k[o:]]
  else:index=all_k
  z=np.ascontiguousarray(matrix[:,index],dtype='f')
  if key.startswith('swap'):
   j=int(key[-1])-1
   moved=np.concatenate([x[b.swap[j][who],m:]for x,b,who in zip(prior.rows,history,rows)])
   z[:,m:]=((moved-mu[m:])/sd[m:]).clip(-4,4)
  x=z[:start]
  def objective(coef):
   val=(x@coef[:-1].astype('f')).astype('f8')+coef[-1]
   err=weight*(expit(val)-responses)
   loss=weight@(np.logaddexp(0,val)-responses*val)
   grad=np.r_[(x.T@err.astype('f')).astype('f8')+RIDGE*coef[:-1],err.sum()]
   return float(loss+.5*RIDGE*(coef[:-1]@coef[:-1])),grad
  initial=np.zeros(len(index)+1)
  initial[-1]=np.log(p/(1-p))
  result=minimize(objective,initial,method='L-BFGS-B',jac=True,options=dict(maxiter=155,ftol=1.e-7,gtol=1.e-5,maxls=40))
  check(result.success and np.isfinite(result.x).all(),str((key,result.message)))
  coeff=np.zeros(len(mu)+1,'f')
  coeff[index]=result.x[:-1];coeff[-1]=result.x[-1]
  scores=z[start:]@coeff[index]+coeff[-1]
  quality[key]=dict(loss=float(result.fun),iterations=int(result.nit),gradient=float(abs(result.jac).max()))
  projection[yname+'_'+key]=scores.astype('f')
  models[yname+'_'+key+'_beta']=coeff
  del z,x
 models['center']=mu.astype('f');models['scale']=sd.astype('f')
 return projection,models,dict(fits=quality,unique_events=int(scale+.5),rows=start,positives=int(responses.sum()))
def rank_eval(order,target):
 lab=target[order]
 check(target.sum()>0)
 return dict(total=int(target.sum()),counts={str(k):int(lab[:k].sum())for k in (10,50,184,512)},
    hits10=np.flatnonzero(lab[:10]).tolist())
def score_prior(date):
 fit_dates=[x for x in HIST if int(x[:4])+2<=int(date[:4])]
 fields=[context_fields(d)for d in fit_dates+[date]]
 truth={d:outcome(d)for d in fit_dates}
 info=aligned(fields)
 pos=np.flatnonzero(fields[-1].risk).astype('i4')
 params={};ranks={};quality={}
 for name in ('event','active'):
  a,b,q=fit(fields,date,truth,name,info)
  ranks.update(a);params.update(b);quality[name]=q
 log('fitted',date,'n',len(pos),'MiB',status())
 p=H/(date+'_opportunity.npz')
 raw.room(4*2**20)
 save(p,**params,**ranks,axis=AX,date=date,rows=pos,earlier=np.array(fit_dates),names=info.names)
 note(p.with_suffix('.json'),dict(code=sha(Path(__file__)),data=sha(p),axis=AX,date=date,plan=sha(HERE_HPA/'PLAN.md'),
         sources={row.date:row.proof for row in fields},quality=quality,training=fit_dates,penalty=RIDGE))
 if date in HIST:
  obs=outcome(date)
  metrics={}
  for kind in ('event','active'):
   y=obs[kind][pos];study={}
   for key in TRIALS_PRIOR:
    score=ranks[kind+'_'+key]
    ix=np.lexsort((pos,-score))
    row=rank_eval(ix,y)
    row.update(ap=float(average_precision_score(y,score)),auroc=float(roc_auc_score(y,score)))
    study[key]=row
   metrics[kind]=study
   log('forecast',date,kind,int(y.sum()),[(k,round(v['ap'],4),v['counts']['184'])for k,v in study.items()])
  note(H/(date+'_prior_eval.json'),dict(history=sha(p.with_suffix('.json')),date=date,metrics=metrics))
def prior_load(d):
 p=H/(d+'_opportunity.npz');receipt=item(p.with_suffix('.json'))
 check(receipt['code']==sha(Path(__file__))and receipt['date']==d)
 pin(p,receipt['data']);x=load(p,'axis','rows','earlier',*['event_'+k for k in TRIALS_PRIOR])
 check(str(x['axis'])==AX and list(x['earlier'])==receipt['training'])
 return x
if __name__=='__main__':
 for d in sys.argv[1:]or WHEN[2:]:score_prior(d)

