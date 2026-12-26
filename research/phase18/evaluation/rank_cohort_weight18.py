"""Distinguish generic exposure and co-nomination from query similarity.

Only pre-period unlabelled bank activations determine the coverage priors.
Static baselines keep the same incoming eligibility gates and substitute
the most usual structural identities. These are diagnostics, never scores
for evaluation outside the two approved late development rosters.
"""
from rank_frequency18 import facts,signs,context,ranked,candidates,merge
from rank_exposure18 import tagged_order
import numpy as np

def historical(archive,frequency,top=12):
 import scipy.sparse as sp
 n=16384;w=20429
 for k in ['site','cover_standard']:
  a=archive[k][:,:top].astype('i4')
  cols=np.flatnonzero(archive['observed']&~archive['known'])
  x=sp.csr_matrix((np.ones(a.size,'i4'),a.ravel(),np.arange(0,a.size+1,top)),shape=(n,w))
  assert (x.sum(1)==top).all()
  if k=='site':b=x
  else:c=x
 cross=(b[:,cols].T@c[:,cols]).toarray().astype('f')
 idx=np.full(w,len(cols),'i4');idx[cols]=np.arange(len(cols))
 p=frequency['site'][cols][:,None]*frequency['cover_standard'][cols][None,:]/n
 gain=np.log((cross+3.)/(p+3.))
 assert np.isfinite(gain).all()
 return {**frequency,'affinity':np.pad(gain,((0,1),(0,1))),'lookup':idx}

def pair_ranking(g,tagged,freq,style):
 site=g['site'];cover=g['cover']
 y=freq['lookup']
 z=freq['affinity'][y[site[:,:,None]],y[cover[:,None,:]]]
 z[site[:,:,None]==cover[:,None,:]]=0.
 if style=='reverse':z=-z
 def exchange(a,k,r):
  order=np.arange(1.,13.)[None,:]
  pop=.6*np.log1p(freq[k][a])+.4*np.log1p(2.*freq[k+'_rr'][a])
  weight=3 if style!='neutral'else 0
  reward=1.75*np.max(r,axis=2)+.45*np.mean(r,axis=2)
  score=-np.log(order+.3)+weight*.43*pop+reward
  ii=np.argsort(-score,axis=1,kind='stable')
  return np.take_along_axis(a,ii,1)
 return exchange(site,'site',z),tagged_order(exchange(cover,'cover_standard',z.transpose(0,2,1)),tagged)

def diagnostic(tagged,frequency,**inputs):
 q=facts(**inputs)
 g=context(q,tagged)
 base=signs(q,'sign')
 raw=candidates(q,g,tagged,frequency,3)
 allow=frequency['lookup']<len(frequency['affinity'])-1
 n=len(q['p'])
 def prior(key,permitted):
  order=np.where(permitted,.6*np.log1p(frequency[key])+.4*np.log1p(2.*frequency[key+'_rr']),-100.)
  top=np.argsort(-order,kind='stable')[:12]
  return np.broadcast_to(top[None,:],(n,12))
 for signal in ('common','rare','raw','static','balanced','neutral','reverse','site','projected','no_chem','no_teacher'):
  ans=raw.copy()
  if signal in ('rare','raw'):
   ans['site'],ans['proj']=ranked(g,tagged,frequency,-1 if signal=='rare'else 0)
  if signal in ('balanced','neutral','reverse'):
   ans['site'],ans['proj']=pair_ranking(g,tagged,frequency,signal)
  if signal=='static':
   ans['site']=prior('site',~q['known'])
   # Keep the same number of projected opportunities per molecule.
   ans['proj']=np.where(ans['proj']>=0,prior('cover_standard',allow),-1)
  if signal=='site':ans['proj']=np.full_like(ans['proj'],-1)
  if signal=='projected':ans['site']=np.full_like(ans['site'],-1)
  if signal=='no_teacher':
   ans['novel']=ans['tight']=ans['null']
  if signal=='no_chem':
   ans['structural']=ans['both']=ans['trigger']=ans['null']
  for mode in ['all','sign']:
   yield signal+'_'+mode,merge(ans,base,mode)
  if signal in ('common','balanced'):
   yield signal+'_rapid',merge(ans,base,'rapid')
   yield signal+'_equal',merge(ans,base,'equal')
   yield signal+'_unvetoed',merge(ans,q['combined'],'all')
   yield signal+'_rapid_unvetoed',merge(ans,q['combined'],'rapid')
   yield signal+'_equal_unvetoed',merge(ans,q['combined'],'equal')
   yield signal+'_sign_unvetoed',merge(ans,q['combined'],'sign')

def setup(x):
 from rank_frequency_data18 import PUB,history,load
 freq,ref=history(x)
 src=load(PUB/'results/spatial/historical.npz','site','cover_standard','known','observed')
 x['frequency']=historical(src,freq)
 return ref
if __name__=='__main__':
 from rank_spatial_eval18 import signature,ELIGIBLE,challenge,predict,score,tsv,STORE,stamp
 m=signature();rows=[];targets=[]
 for name in ELIGIBLE:
  s,ix,x,ctrl,scopes,proof,expected=challenge(name,m)
  setup(x);out=predict(x,diagnostic)
  result,contrib=score(s,ix,x,ctrl,scopes,expected,out)
  rows+=result;targets+=contrib
  for r in result:
   if r['scope']=='identity'and r['method'].endswith('_all'):stamp(name,r['method'],round(r['map10'],6),r['A10'],r['W10'])
  del s,ix,x,ctrl,scopes,out
 tsv(STORE/'conditional.tsv',rows)
 tsv(STORE/'conditional_target.tsv',targets)
