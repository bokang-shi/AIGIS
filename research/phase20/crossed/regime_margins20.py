"""Integrate frozen sampling-composition scores over a historical counterparty bank."""
from base20 import *
import regime20 as r
from scipy.special import expit,logit,softmax
import multiprocessing as mp
TAG='bindingdb'
PIN='796db693c97a97e774b92ed8f63d91b2bf0840746742ce46448abb6c5990b40c'
HERE=RUN/'regime_location_a'
SAMPLE=384

def read():
 reg=r.HERE/'report'/TAG
 cert=get(pin_file(reg/'verified.json',PIN))
 for f,h in cert['protocol'].items():pin_file(ROOT/f,h)
 archive=array(pin_file(reg/'forecasts.npz',cert['files']['forecasts.npz']))
 data=r.ancestor.read(TAG)
 for sd,(z,s) in data.items():
  np.testing.assert_array_equal(z['fold'],archive['fold'+str(sd)])
  u=dict(zip(archive['names'].tolist(),archive[str(sd)].T,strict=True))
  np.testing.assert_allclose(u['aligned_independent'],s['aligned_independent'],atol=1.e-6)
  s.update(u)
 return data,{x['key']:x for x in cert['models']}
def pin_file(f,h):
 assert sha(f)==h,f
 return f
def predict(X,fit,heads):
 # Evaluate several distributions in a single matrix multiplication.
 n=len(X)
 keys=[h+'__param' for h in heads]
 param=np.column_stack([fit[k]for k in keys])
 prior=np.hstack([fit[h+'__prior']for h in heads])
 logits=X.astype('d')@param+prior
 starts=np.r_[0,np.cumsum([fit[k].shape[1]for k in keys])]
 result=[]
 for j,h in enumerate(heads):
  y=logits[:,starts[j]:starts[j+1]].reshape(n,-1,2)
  y-=y.max((1,2),keepdims=True)
  p=np.exp(y).sum(1)
  ratio=np.log(p[:,1])-np.log(p[:,0])
  base=fit[h+'__counts']+1.
  weights=base.reshape(-1,2).sum(1)/base.sum()
  fixed=expit(y[:,:,1]-y[:,:,0])@weights
  result.append(ratio-logit(fixed.clip(1.e-8,1.-1.e-8)))
 return np.column_stack(result)
def integrate(person,reference,fit,keys,swap):
 count,depth=len(person),len(reference)
 result=np.zeros((count,len(keys)))
 for i in range(0,count,20):
  x=person[i:i+20];a=np.repeat(x,depth,axis=0)
  b=np.tile(reference,(len(x),1))
  z=r.cross(b,a) if swap else r.cross(a,b)
  result[i:i+len(x)]=predict(z,fit,keys).reshape(len(x),depth,-1).mean(1)
 return result
def kernel(person,reference,query,partners,fit,keys):
 # Use similarities to the historical drugs that occasioned these receptors.
 keys=keys[:3];depth=len(reference);answer=[]
 for i in range(0,len(person),20):
  x=person[i:i+20]
  weight=softmax(5.0*(query[i:i+len(x)]@partners.T),axis=1)
  z=r.cross(np.repeat(x,depth,axis=0),np.tile(reference,(len(x),1)))
  score=predict(z,fit,keys).reshape(len(x),depth,len(keys))
  answer.append(np.einsum('ij,ijk->ik',weight,score))
 return np.concatenate(answer)
def worker(task):
 sd,c=task;now=time.monotonic()
 z,s=DATA[sd]
 i,j=cut(z['fold'],c);disjoint(z,i,j)
 k=f'{sd}_{c:02d}';card=MAP[k]
 assert card['spec']['axes']==SOURCE and card['spec']['train']==digest(i)and card['spec']['test']==digest(j)
 sig=dict(regime=PIN,training=card['model'],cell=k,script=CODE,sample=SAMPLE)
 out=HERE/'fits'/(k+'.npz');meta=out.with_suffix('.json')
 if meta.exists():
  rec=get(meta);assert rec['spec']==sig;pin_file(out,rec['forecast']);return rec
 fit=array(pin_file(r.MODEL/TAG/out.name,card['model']))
 archive=array(pin_file(r.HERE/'fits'/TAG/out.name,card['forecast']))
 names=archive['names'].tolist()
 assert np.array_equal(fit['train'],i)and np.array_equal(archive['held'],j)
 x,t,shuffled,config=r.view(z,i,j,sd*211+c*503)
 for k0,v in config.items():np.testing.assert_array_equal(v,fit[k0])
 a,b=x[len(i):],t[len(i):]
 fields=list(r.GAMMA)
 locid=np.random.default_rng(sd*601+c).choice(len(i),SAMPLE,replace=False)
 # Only the genuine protein and within-sign regime-control fits use intact
 # historical references. The shuffled-training model maps those references
 # through its original permutation.
 dm,pickD,backD=np.unique(z['drug'][j],return_index=True,return_inverse=True)
 pm,pickP,backP=np.unique(z['t'][j],return_index=True,return_inverse=True)
 pred={};over=0.
 for label,suffix,protein in [('real','',t),('null','_swap',shuffled),('rotate','_shuffle',t)]:
  keys=[h+suffix for h in fields]
  direct=predict(r.cross(a,b),fit,keys)
  target=archive['x'][:,[names.index(key+'__composition')for key in keys]]
  err=np.max(abs(direct-target));over=max(over,err)
  assert err<2.e-5
  mean=integrate(a[pickD],protein[locid],fit,keys,False)[backD.ravel()]
  receptor=integrate(b[pickP],x[locid],fit,keys,True)[backP.ravel()]
  pred[label+'_drug']=mean.mean(1)
  pred[label+'_protein']=receptor.mean(1)
  pred[label+'_partial']=direct.mean(1)-receptor.mean(1)
  pred[label+'_repeat']=mean[:,-1]
  if label=='real':
   pred['new_pair']=direct.mean(1)-mean.mean(1)-receptor.mean(1)
   pred['repeat_partial']=direct[:,-1]-receptor[:,-1]
   pred['family_drug']=mean[:,:2].mean(1)
   weighted=kernel(a[pickD],protein[locid],a[pickD],x[locid],fit,keys)[backD.ravel()]
   pred['neighbour']=weighted.mean(1)
   pred['neighbour_repeat']=weighted[:,-1]
   np.testing.assert_allclose(.5*direct.mean(1),s['marginal_gain'][j]-s['aligned_independent'][j],rtol=1.e-5,atol=2e-6)
 save(out,query=j,train=i,bank=i[locid],names=np.asarray(list(pred)),values=np.column_stack(list(pred.values())))
 rec=dict(key=k,spec=sig,forecast=sha(out),error=float(over),rows=len(j),seconds=time.monotonic()-now)
 write(meta,rec);log('MARGINAL',k,round(rec['seconds'],1),rec['error']);return rec
def assemble(ledger):
 signed={v['key']:v for v in ledger}
 data={}
 for sd,(z,s)in DATA.items():
  terms={}
  for c in range(16):
   key=f'{sd}_{c:02d}'
   v=array(pin_file(HERE/'fits'/(key+'.npz'),signed[key]['forecast']))
   i,j=cut(z['fold'],c);np.testing.assert_array_equal(v['train'],i);np.testing.assert_array_equal(v['query'],j)
   for name,vec in zip(v['names'].tolist(),v['values'].T,strict=True):
    if name not in terms:terms[name]=np.full(len(z['y']),np.nan)
    terms[name][j]=.50*vec
  assert all(np.isfinite(v).all() for v in terms.values())
  ref={k:s[k]for k in ('initial','reference','midpoint','point_base','aligned_independent','aligned_both_conditional',
                      'marginal_gain','receptor_swap','repeat_composition','drug_composition','relabel')}
  a=s['aligned_independent'];h=s['aligned_both_conditional']
  v=terms['real_drug'];f=terms['real_partial'];repeat=s['repeat_composition']-a
  for k,x in terms.items():ref[k]=a+x
  ref['equilibrium']=a+.5*(v+f)
  ref['equal_repeat']=a+.5*(terms['real_repeat']+terms['repeat_partial'])
  ref['chemical_majority']=a+(.5*v+.25*terms['null_drug']+.25*terms['neighbour'])
  ref['repeat_average']=a+.5*(repeat+v)
  ref['assay_prior']=a+.5*(terms['real_drug']+terms['null_drug'])
  ref['direction_control']=a-v
  ref['full_mix']=a+.5*(v+s['marginal_gain']-a)
  ref['partial_mix']=a+.5*(f+s['marginal_gain']-a)
  ref['stable_receptor']=a+v+.3*terms['real_protein']
  ref['conditional']=h+v
  ref['conditional_repeat']=h+terms['real_repeat']
  ref['conditional_joint']=h+f
  ref['matched_conditional']=h+terms['null_drug']
  ref['moderate']=.5*(a+h)+v
  ref['moderate_repeated']=.5*(a+h)+terms['real_repeat']
  data[sd]=(z,ref)
 sign_report(TAG,HERE,data,'real_drug',CODE,ledger,
    ['aligned_independent','aligned_both_conditional','marginal_gain','null_drug','rotate_drug','receptor_swap'])
 out=HERE/'report'/TAG
 table0={x['method']:x for x in csv.DictReader((out/'summary.tsv').open(),delimiter='\t')}
 for k,ref in [('real_drug','aligned_independent'),('conditional','aligned_both_conditional')]:
  assert abs(float(table0[k]['within_drug'])-float(table0[ref]['within_drug']))<1e-8
def main():
 global DATA,MAP,CODE,SOURCE
 DATA,MAP=read()
 CODE={k:sha(ROOT/k)for k in ('regime20.py','regime_margins20.py','MARGINS.md','base20.py','score20.py')}
 r.A,SOURCE=views(TAG,[*r.DRUG,*r.PROTEIN])
 with ProcessPoolExecutor(max_workers=min(THREADS,22),mp_context=mp.get_context('fork'))as pool:
  ledger=list(pool.map(worker,[(sd,c)for sd in SEEDS for c in range(16)]))
 assemble(ledger)
if __name__=='__main__':
 with threadpool_limits(1):main()
