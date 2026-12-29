"""Experimental stages 3–5. A shared, variable-width slate for offline and live predictions.

No fit reads a protein index, accession, test prevalence or gene name as a feature.
Unknown outcomes compete for rank but are excluded from pharmacological losses.
"""
from panel18 import *
import argparse
from scipy.special import expit
STAGES=('receiver','field','within','local','transport','prior')
MODAL=('assoc','measured','paired','relative','balanced')
BRANCHES=('admission','discovery','selective','direct','retention','combined')
INTERACT=('active','response','association','combined','relative','balanced','outreach')
def recipes(profile='core'):
 keys={key:96 for key in STAGES}
 if profile!='reference':keys.update({'m_'+k:72 for k in MODAL})
 if profile in ('admit','all'):keys.update({'g_'+k:72 for k in BRANCHES})
 if profile in ('interaction','all'):keys.update({'i_'+k:72 for k in INTERACT})
 return keys
def model_root():
 return A/'full/phase17/deploy' if LOCAL else I/'receiver'
def receiver_name(panel_name):
 return {'prot0':'prot0','family1':'family1','offaxis_bdb':'bdb'}.get(panel_name,'common')
def describe_receptors(fit):
 source=model_root()/(fit+'.npz')
 assert sha(source)==load(source.with_suffix('.json'))['sha256']
 b=read(source,'acc','group','library','lig','target','label','donors','metadata','breadth')
 z=axis();n=len(z['acc'])
 assert np.array_equal(z['acc'],b['acc'])
 index=z['legacy_to_row'][b['donors']][b['target']]
 def support(y):
  ok=(b['label']==y)&(index>=0)
  k=np.unique(b['lig'][ok].astype('i8')*n+index[ok])
  return np.bincount(k%n,minlength=n).astype('i4')
 act=support(1);weak=support(0)
 known=(act+weak)>0
 assert np.array_equal(known,b['group']==2)
 return dict(group=b['group'].astype('i4'),act=act,weak=weak,fit=fit,meta=b['metadata'],sha=sha(source))
def take(values,idx):
 return np.take_along_axis(values,idx,axis=1)
def signed(x):
 return np.sign(x)*np.log1p(np.abs(x))
def slate(source,bank,profile='core'):
 """Union top source candidates. Sparse cutoffs never insert the first protein for padding."""
 widths=recipes(profile)
 if set(widths)-source.keys():raise KeyError('Missing sources '+str(set(widths)-source.keys()))
 n=len(source['receiver'][0]);d=len(bank['act']);ranged=np.arange(n,dtype='i8')[:,None]*d
 # The first 32–96 receiver slots are allocated by confidence. Each other
 # source can contribute its own unique proteins beyond the reference list.
 allids=[];source_data={}
 for tag,w in widths.items():
  ids,s=source[tag]
  ids=ids[:,:w].astype('i4');s=s[:,:w].astype('f')
  if ids.shape!=(n,w) or s.shape!=(n,w):raise ValueError(tag+' wrong slate shape '+str(ids.shape))
  if ids.min()<0 or ids.max()>=d or not np.isfinite(s).all()or not (np.diff(s,axis=1)<=1.e-6).all()or not(np.diff(np.sort(ids,axis=1),axis=1)>0).all():
   raise ValueError(tag+' invalid source order')
  span=(s[:,:1]-s[:,-1:]).clip(.0001);z=(s-s[:,9:10])/span
  code=ranged+ids
  # Keep full first bank; smaller auxiliary slates vary with source concentration.
  cap=np.full(n,w,'i4') if tag=='receiver' else np.clip((w*(1.-.48*z[:,0].clip(0,1))).astype('i4'),24,w)
  allids.append(code[np.arange(w)<cap[:,None]])
  source_data[tag]=(code,s,z)
 pairs=np.unique(np.concatenate(allids));q=(pairs//d).astype('i4');idx=(pairs%d).astype('i4')
 offsets=np.r_[0,np.cumsum(np.bincount(q,minlength=n))].astype('i4')
 out={};ranks={};levels={};raws={}
 for tag,(code,s,z)in source_data.items():
  loc=np.searchsorted(pairs,code)
  ok=pairs[loc.clip(0,len(pairs)-1)]==code
  col=loc[ok];row,k=np.nonzero(ok)
  a=np.zeros(len(pairs),'f');a[col]=1/np.sqrt(1+k)
  b=np.full(len(pairs),-1.35,'f');b[col]=z[ok].clip(-1,1)
  zraw=np.full(len(pairs),np.nan,'f');zraw[col]=s[ok]
  out[tag+'__rank']=ranks[tag]=a;out[tag+'__margin']=levels[tag]=b;raws[tag]=zraw
  # One confidence feature per query, independent of companion queries.
  if tag in ('receiver','field','local','m_assoc','m_measured','g_admission','i_active','i_response'):
   out[tag+'__concentration']=z[q,0]
   out[tag+'__scale']=signed((s[q,0]-s[q,-1]))
 group=bank['group'][idx]
 out.update(observed=(group==2).astype('f'),linked=(group==1).astype('f'))
 out['log_active']=np.log1p(bank['act'][idx]);out['log_weak']=np.log1p(bank['weak'][idx])
 out['weak_fraction']=(bank['weak'][idx]+1.)/(bank['act'][idx]+bank['weak'][idx]+3.)
 confidence=np.stack(list(ranks.values()),1)
 out['share_top10']=(confidence>=.3162277).mean(1)
 out['any_nomination']=(confidence>0).mean(1)
 out['best_nomination']=confidence.max(1)
 out['dispersion']=confidence.std(1)
 out['consensus']=confidence.mean(1)
 out['size']=np.log1p(np.diff(offsets)[q])
 # Response-specific signals are routed separately through pharmacological refinement.
 selective=[levels[k]for k in ('m_measured','i_response','g_selective','transport')if k in levels]
 out['response_contrast']=np.mean(selective,0)-levels['field']
 out['discordance']=levels['within']-levels['receiver']
 x=np.column_stack(list(out.values())).astype('f')
 assert np.isfinite(x).all()and (np.diff(offsets)>=96).all()
 return dict(ids=idx,q=q,offset=offsets,x=x,columns=list(out),group=group,ranks=ranks,gaps=levels,raw=raws,bank=bank)
def weak_score(g):
 return np.mean([g['gaps'][k]for k in ('m_measured','i_response','g_selective','transport')if k in g['gaps']],axis=0)
def group_assign(g,within):
 # Preserve the receiver's empirical training-stratum allocation while
 # allowing any nominated protein within a stratum to win that position.
 keys=g['q']*3+g['group'];ids=g['ids'];prior=g['gaps']['receiver']
 winners=np.lexsort((ids,-within,keys));slots=np.lexsort((ids,-prior,keys))
 val=np.empty(len(winners),'f')
 val[winners]=prior[slots]
 return val
def candidates(g,pred=None):
 a=g['gaps']['receiver'];r=g['ranks']['receiver']
 field=g['gaps']['field'];within=g['gaps']['within']
 rsp=weak_score(g)
 pooled=np.stack(list(g['ranks'].values()),axis=1)
 confidence=pooled.mean(1)
 scores=dict(receiver=a,agreement=.40*r+.60*confidence)
 scores['untuned']=group_assign(g,.50*within+.20*field+.20*a+.10*rsp)
 if pred is not None:
  utility,prob,pref=pred
  u=utility
  # utility is a ranking score, not a biochemical probability.
  scores.update(learned=u,partner=prob,local_gate=group_assign(g,u),
                selective_gate=group_assign(g,u+.36*pref),soft_gate=.22*u+a,
                protected_gate=group_assign(g,.12*u+a),sensitive=.21*u+.15*pref+a)
 return scores
def rank(g,score,k=100):
 size=np.diff(g['offset']);k=min(k,int(size.min()))
 order=np.lexsort((g['ids'],-score,g['q']));index=g['offset'][:-1,None]+np.arange(k)
 take=order[index]
 return g['ids'][take],score[take],take
def training_labels(p):
 if p['name']not in ('prot0','family1'):raise ValueError('Only historical held discovery labels can train the meta ranker')
 z=axis();s=read(B/'study.npz','t','i','doc','y','lig')
 tt=z['legacy_to_row'][s['t']]
 use=(np.isin(s['i'],p['ix'])&np.isin(tt,np.unique(p['target']))&~np.isin(s['doc'],p['trdoc']))
 assert not np.isin(s['lig'][use],s['lig'][p['tr']]).any()
 assert not np.isin(s['i'][use],p['lig']).any()
 assert not np.isin(z['seq_group'][tt[use]],z['seq_group'][p['hold']]).any()
 q,t,y,_=unique_pairs(np.searchsorted(p['ix'],s['i'][use]),tt[use],s['y'][use],p['n'])
 keys=lambda q,t:q.astype('i8')*p['n']+t
 u=keys(p['q'],p['t']);v=keys(q,t)
 assert not np.intersect1d(u,v).size
 return dict(known=(q,t,y),positive=np.r_[u[p['y']==1],v[y==1]],weak=np.r_[u[p['y']==0],v[y==0]])
def source_paths(name,profile,modal='m_early_59183',interaction='i_local_6499'):
 fit=receiver_name(name)
 ret={k:R/'auxiliary/receiver'/name/('r_'+fit+'_'+k+'.npz')for k in STAGES}
 ret.update({'m_'+k:O/'modal'/name/(modal+'_'+k+'.npz')for k in MODAL})
 ret.update({'g_'+k:O/'fixed/expanded'/name/('admit18_'+k+'.npz')for k in BRANCHES})
 ret.update({'i_'+k:O/'interaction'/name/(interaction+'_'+k+'.npz')for k in INTERACT})
 return {k:ret[k]for k in recipes(profile)}
def inputs_for(p,profile,**kwargs):
 paths=source_paths(p['name'],profile,**kwargs);meta={}
 digest=groupcheck(p)
 recorded={}
 for f in J.glob('*.json'):
  recorded.update(load(f).get('files',{}))
 if profile in ('admit','all'):
  fixes=load(F/'fixed/expanded'/(p['name']+'_complete.json'))['files']
  recorded.update({str((O/'fixed/expanded'/p['name']/k).relative_to(R)):v for k,v in fixes.items()})
 sources={}
 for k,f in paths.items():
  checksum=sha(f);assert checksum==recorded[str(f.relative_to(R))],k
  z=read(f,'top','top_scores','axis_sha256','source_sha')
  assert str(z['source_sha'])==digest and str(z['axis_sha256'])==str(axis()['axis_sha256'])
  sources[k]=z['top'],z['top_scores'];meta[k]=checksum
 return sources,meta
def blocks(p,src,bank,profile,block=512):
 for i in range(0,len(p['ix']),block):
  subset={k:(u[i:i+block],v[i:i+block])for k,(u,v)in src.items()}
  yield i,slate(subset,bank,profile)
