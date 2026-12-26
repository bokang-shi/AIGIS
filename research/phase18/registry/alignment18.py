"""Does the gain require assigning the right ordered slate to each query?

Compute the exact mean AP under every permutation of the fixed query slates,
and sample a paired permutation reference for dispersion. The same rank, target
frequency and target co-occurrence are retained. Measurement labels never enter
prediction. These are descriptive diagnostics on adaptive development panels.
"""
from core import *
from replay_audit import panel18,bypair,bootstrap,SC
from itertools import permutations
import argparse
F=Z/'full';O=F/'phase17';H=O/'presence';D=O/'evidence';E=Z.parent/'evaluation'
EXTERNAL={'offaxis':'common','offaxis_bdb':'bdb','offaxis_natural':'common','offaxis_c34_clean':'common'}
HISTORICAL=('prot0','family1')
SEED=558193
def context(top,q,t):
 # top includes all eligible slates. q,t are sorted and deduplicated positive
 # coordinates. A query can contribute weak observations but no AP.
 c=np.bincount(q,minlength=len(top));m=np.sum(c>0)
 idx,small=np.unique(t,return_inverse=True);small=small.ravel()
 lut=np.full(20429,-1,dtype='i4');lut[idx]=np.arange(len(idx));cand=lut[top]
 rr=np.zeros((len(top),len(idx)),np.uint8)
 i,j=np.nonzero(cand>=0);rr[i,cand[i,j]]=j+1
 # T[u,t] is the sum of 1/k across slates with receptor t at k and
 # receptor u at or before k. The diagonal contributes the first hit.
 tally=np.zeros((len(idx),len(idx)),float)
 for k in range(10):
  prev=cand[:,:k+1];target=cand[:,k]
  a,b=np.nonzero((prev>=0)&(target[:,None]>=0))
  np.add.at(tally,(prev[a,b],target[a]),1./(k+1))
 all_counts=c[q];start=c.cumsum()-c
 exp=np.zeros(len(t),float)
 for j in range(c.max()):
  sel=np.flatnonzero(all_counts>j)
  exp[sel]+=tally[small[start[q[sel]]+j],small[sel]]
 d=np.minimum(10,all_counts)
 # Use the same weighting convention as the existing paired bootstrap.
 exp*=all_counts/(d*len(top))
 # Compact list of distinct relevant pairs per query for exact AP in each draw.
 multi=np.flatnonzero(all_counts>1);a=[];b=[]
 for j in range(c.max()):
  z=multi[all_counts[multi]>j]
  other=start[q[z]]+j;keep=z!=other
  a.extend(z[keep]);b.extend(other[keep])
 return exp,rr,small,np.asarray(a,dtype='i4'),np.asarray(b,dtype='i4'),d,m
def sample(bank,q,rr,small,a,b,d,m):
 # Include the observed identity assignment for a separate numeric check.
 hit=np.where(np.arange(11)>0,1./np.maximum(1,np.arange(11)),0.)
 out=[]
 for j in range(0,len(bank),12):
  r=rr[bank[j:j+12,q],small]
  v=hit[r]/d[None]
  value=v.sum(1)
  if len(a):value+=(v[:,a]*((r[:,b]>0)&(r[:,b]<r[:,a]))).sum(1)
  out.extend((value/m).tolist())
 return np.array(out)
def test_small():
 # Exhaustive oracle includes unmeasured, multi-active and single-active cases.
 x=np.arange(50).reshape(5,10)%19
 q=np.array([0,0,0,1,2,2,4]);t=np.array([0,8,10,12,4,7,0]);ids=np.unique(q)
 z=np.array(list(permutations(range(5))));ev,*part=context(x,q,t)
 sampled=sample(z,q,*part)
 brute=[]
 for p in z:
  y,w=bypair(x[p][ids],np.searchsorted(ids,q),t);brute.append(np.average(y[:,0],weights=w))
 np.testing.assert_allclose(sampled,brute,rtol=1.e-14,atol=1.e-14)
 np.testing.assert_allclose(np.mean(sampled),np.average(ev,weights=w),rtol=1.e-14)
def load(name):
 src=[]
 if name in HISTORICAL:
  p=panel18.panel(name);f=O/(name+'.npz');base=read(f,'top10','qix','study_i')
  f1=H/'results'/(name+'.npz');s=read(f1,'original','full_high','full_linked','full_both')
  f2=H/'protected'/(name+'.npz');pr=read(f2,'full_high_both','full_high_linked','shuffled_both')
  src.extend([f,f1,f2,SC,R17/(name+'.npz'),R17/'study.npz'])
  assert np.array_equal(s['original'],base['top10'])
  top={'baseline':s['original'],'high':s['full_high'],'linked':s['full_linked'],'both':s['full_both']}
  top.update({'direct_'+k:v for k,v in pr.items()})
  keep=p['y']==1
  q=np.searchsorted(base['qix'],p['q'][keep]);t=p['t'][keep]
  assert np.array_equal(base['qix'][q],p['q'][keep])
  lig=read(R17/'study.npz','ids')['ids'][base['study_i']]
  z=read(SC,'sc','keys');sc=z['sc'][lig].astype('i8');sc=np.where(sc<0,-2-z['keys'][0,lig].astype('i8'),sc)
  y=np.ones(len(q),'i1');scopes={'all':np.ones(len(q),bool)}
 else:
  fit=EXTERNAL[name];path=E/(name+'.npz');src.append(path)
  q,t,y,sc=[read(path,k)[k] for k in ('q','t','y','scaffold_group')]
  scopes={'all':np.ones(len(t),bool)}
  if name=='offaxis':
   fp=E/'novelty18.npz';fc=E/'offaxis_diagnostics.npz'
   v=read(fp,'q','t','panel_sha256','no_earlier_chemical_or_scaffold','no_earlier_target')
   c=read(fc,'t','panel_sha256','broad_clean');src.extend([fp,fc])
   assert str(v['panel_sha256'])==str(c['panel_sha256'])==sha(path)
   assert np.array_equal(v['q'],q)and np.array_equal(v['t'],t)and np.array_equal(c['t'],t)
   novel=v['no_earlier_chemical_or_scaffold'].astype(bool)
   scopes.update(no_earlier_series=novel,no_earlier_series_broad_clean=novel&c['broad_clean'],no_earlier_target=v['no_earlier_target'])
  top={}
  paths={'baseline':O/'external'/name/(fit+'_receiver.npz')}
  for tag,key in [('high','full_high'),('linked','full_linked'),('both','full_both'),('network','network'),('shuffled','shuffled')]:
   paths[tag]=H/'results'/name/(fit+'_presence_'+key+'.npz')
  for key in ('full_high_both','full_high_linked','shuffled_both','network_both'):
   paths['direct_'+key]=H/'protected'/name/(fit+'_'+key+'.npz')
  for key,f in paths.items():
   a=read(f,'order','panel_sha256');assert str(a['panel_sha256'])==sha(path);top[key]=a['order'];src.append(f)
 f=H/'roster'/(name+'_order.npz');src.append(f)
 for key,v in read(f,'full_high','full','network','shuffled').items():top['guarded_'+key]=v
 assert len(sc)==len(top['baseline'])and all(tops.shape==(len(sc),10)for tops in top.values())
 return q,t,y,sc,top,scopes,src
def analyse(name,draws):
 q0,t0,y0,sc,tops,scopes,src=load(name)
 rows=[];bounds=[];vectors={}
 for scope,mask in scopes.items():
  assert mask.dtype==bool
  ids,qall=np.unique(q0[mask],return_inverse=True);qall=qall.ravel()
  pos=y0[mask]==1;q=qall[pos];t=t0[mask][pos];weak=t0[mask][~pos]
  qids,qp=np.unique(q,return_inverse=True);qp=qp.ravel()
  n=len(ids);rng=np.random.default_rng(SEED)
  bank=np.empty((draws+1,n),'i4');bank[0]=np.arange(n)
  for r in range(1,len(bank)):bank[r]=rng.permutation(n)
  residual={};stats=[];means={};sampled={}
  for method,pred in tops.items():
   top=pred[ids].astype('i4');actual,w=bypair(top[qids],qp,t)
   expected,*ctx=context(top,q,t)
   ap=float(np.average(actual[:,0],weights=w));mu=float(np.average(expected,weights=w))
   values=sample(bank,q,*ctx)
   np.testing.assert_allclose(ap,values[0],rtol=1.e-12,atol=1.e-14)
   sampled[method]=values;means[method]=(ap,mu)
   vectors[scope+'__'+method]=values
   residual[method]=actual[:,0]-expected
   count=np.bincount(top.ravel(),minlength=20429)
   obs=int((top[qall[~pos]]==weak[:,None]).any(1).sum())
   weak_mu=float(count[weak].sum()/n)
   stats.append(dict(panel=name,scope=scope,method=method,slates=n,positive_queries=len(qids),pairs=len(t),
      receptors=len(np.unique(t)),scaffolds=len(np.unique(sc[ids[q]])),observed=ap,exact_permuted=mu,
      query_excess=ap-mu,mean_shuffled=float(values[1:].mean()),shuffled_as_large=int((values[1:]>=ap).sum()),draws=draws,
      measured_weak=len(weak),observed_weak_hits=obs,expected_weak_hits=weak_mu,
      positive_hits=int((top[q]==t[:,None]).any(1).sum()),expected_positive_hits=float(count[t].sum()/n)))
  baseline,base_freq=means['baseline']
  names=list(residual);mat=np.column_stack([residual[k]-residual['baseline']for k in names])
  alt=np.average(mat,axis=0,weights=w)
  lo,hi=bootstrap(mat,t,sc[ids[q]],w,reps=1200)
  for j,row in enumerate(stats):
   method=row['method'];ap,mu=means[method];delta=ap-baseline;df=mu-base_freq
   change=sampled[method]-sampled['baseline']
   np.testing.assert_allclose(alt[j]+df,delta,rtol=1.e-12,atol=1.e-14)
   influence=np.bincount(t,weights=mat[:,j]*w);keep=t!=np.argmax(abs(influence))
   rows.append(dict(**row,delta=delta,frequency_part=df,alignment_part=delta-df,
       low_alignment=lo[j],high_alignment=hi[j],paired_as_large=int((change[1:]>=delta-1.e-14).sum()),
       omit_top_alignment=float(np.average(mat[keep,j],weights=w[keep]))if keep.any()else None))
  print(name,scope,n,len(qids),[(r['method'],round(r['delta'],6),round(r['frequency_part'],6),round(r['alignment_part'],6))for r in rows if r['scope']==scope and r['method']in ('high','guarded_full_high','direct_full_high_both')],flush=True)
 tablefile=D/(name+'_alignment.tsv');table(tablefile,rows)
 m=D/(name+'_alignment.npz');npz(m,**vectors,draws=draws,seed=SEED)
 final('full/phase17/evidence/'+name+'_alignment',[W/'alignment18.py',W/'replay_audit.py',W.parent/'engine/panel18.py'],src,[tablefile,m],
    seed=SEED,draws=draws,oracle='All 120 permutations of a multi-positive synthetic panel matched direct AP computation to 1e-14.',
    interpretation='Exact counterfactual assignment of whole ranked slates across all eligible queries. Paired receptor and scaffold intervals condition on the existing bank of slates. Development diagnostics only.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('panels',nargs='+',choices=[*HISTORICAL,*EXTERNAL]);p.add_argument('--draws',type=int,default=255)
 args=p.parse_args();test_small()
 for panel in args.panels:analyse(panel,args.draws)
