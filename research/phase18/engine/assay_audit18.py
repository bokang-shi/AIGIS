"""Paired molecule-, scaffold-, patent- and receptor-level uncertainty.
Resamples are exploratory after model selection and describe this development set.
An overlap between studies makes them a single independent block.
"""
from paths18 import *
from metric_light18 import panel,controls,paired,population,performance
import gc
def union_blocks(n,key,codes,use):
 parent=np.arange(n,dtype='i4')
 def get(i):
  while parent[i]!=i:
   parent[i]=parent[parent[i]];i=parent[i]
  return i
 store={}
 for j,c in zip(key,codes):
  if use[j]:
   if c in store:
    i=get(store[c]);u=get(j)
    if i!=u:parent[i]=u
   else:store[c]=j
 return np.array([get(i)for i in range(n)])
def paired_ci(delta,ok,groups,seed,iterations=1999):
 _,ix=np.unique(groups[ok],return_inverse=True)
 ix=ix.ravel();count=np.bincount(ix);n=len(count);total=np.bincount(ix,weights=delta[ok])
 rng=np.random.default_rng(seed)
 boot=[]
 for i in range(0,iterations,40):
  jj=rng.integers(n,size=(min(40,iterations-i),n),dtype='i4')
  boot.extend(total[jj].sum(1)/count[jj].sum(1))
 lo,hi=np.quantile(boot,[.025,.975])
 return dict(blocks=n,largest=int(count.max()),equal=np.mean(total/count),lo=lo,hi=hi,
   leave_one_min=np.min((total.sum()-total)/(count.sum()-count).clip(1)),wins=int((total>1.e-8).sum()),losses=int((total< -1.e-8).sum()))
def packs(n):
 d,keep,ix=panel(n);standard=controls(n)['chemical_combined'];nq=len(standard)
 def complete(x):
  assert x.shape==(len(ix),10)
  out=standard.copy();out[ix]=x;return out
 verified('assay_merge_'+n);verified('independent_shrinkage_'+n)
 names=['native_all_base','main_all_prior','main_all_prior_sure','main_all_base_sure','strict_all_base','strict_all_prior','strict_all_prior_sure',
        'native_all_prior_sure','main_sign_prior_sure','main_all_prior_shield','anchored_all_prior_sure','consensus_all_prior_sure']
 if n=='supported_late':names+=['native_restricted','main_restricted','strict_restricted','consensus_restricted','placebo_restricted']
 z=read(O/'cross_assay'/('integrated_'+n+'.npz'),'origin',*names)
 assert np.array_equal(z.pop('origin'),ix)
 modes={k:complete(x)for k,x in z.items()}
 p=read(O/'independent_structure'/('integrated_'+n+'.npz'),'origin','all_projection_static','all_projection_toward','all_projection_reversal')
 assert np.array_equal(p.pop('origin'),ix)
 modes.update({k:complete(x)for k,x in p.items()})
 x=read(O/'switch'/(n+'.npz'),'query_origin','breadth')
 assert np.array_equal(x['query_origin'],np.arange(nq))
 modes['breadth']=x['breadth']
 modes['distinct']=read(O/'atlas/policy'/(n+'.npz'),'distinct')['distinct']
 if n=='supported_late':modes['chemical']=standard
 return d,keep,modes
def run(n):
 tag='assay_audit_'+n
 if (J/(tag+'.json')).exists():verified(tag);return
 d,keep,orders=packs(n)
 g={'screened':keep};q=d['q'];t=d['t'];y=d['y'];nq=len(d['query_group'])
 info=read(I/'evaluation'/(n+'.npz'),'report_endpoint','year')
 if n=='offaxis':
  g['hard']=keep&population(n)[1]['hard']
  qrm=q[d['acc']=='Q08211']
  g['other_queries']=keep&~np.isin(q,qrm)
  g['other_targets']=keep&~np.isin(q,q[np.isin(d['acc'],['Q08211','Q96QP1','O00411'])])
 for nm in ['A','I']:
  mask=np.unique(d['report_pair'][info['report_endpoint']==nm]);g['endpoint_'+nm]=keep&np.isin(np.arange(len(q)),mask)
 pairs=[('native_all_base','breadth'),('native_all_base','distinct'),('strict_all_prior_sure','native_all_base'),
 ('strict_all_prior_sure','native_all_prior_sure'),('main_all_prior_sure','native_all_base'),('main_all_prior_sure','native_all_prior_sure'),
 ('strict_all_prior_sure','breadth'),('main_all_prior','native_all_base'),('main_all_prior_sure','breadth'),
 ('all_projection_toward','all_projection_static'),('all_projection_toward','all_projection_reversal')]
 if n=='supported_late':
  pairs+=[('native_restricted','chemical'),('main_restricted','native_restricted'),('strict_restricted','native_restricted'),
    ('main_restricted','chemical'),('strict_restricted','chemical'),('main_all_prior_sure','chemical')]
 summaries=[];cis=[];per_target=[];cost=[]
 for label,mask in g.items():
  if y[mask].sum()==0:continue
  vals={};hit={};rank={}
  for k,p in orders.items():
   a,b,ok=performance(d,mask,p)
   match=(p[q]==t[:,None]);hit[k]=match.any(1);rank[k]=np.where(hit[k],match.argmax(1)+1,0)
   receptor=np.unique(t[mask&(y==1)])
   count=np.bincount(t[mask&(y==1)],minlength=20429)
   got=np.bincount(t[mask&(y==1)&hit[k]],minlength=20429)
   macro=np.mean(got[receptor]/count[receptor])
   summaries.append(dict(panel=n,group=label,method=k,**a,target_recall=macro,unique_targets=len(receptor)))
   vals[k]=b
  if label=='screened':
   for target in np.unique(t[mask]):
    v=mask&(t==target)
    for k in orders:
     e=v&(y==1)
     per_target.append(dict(panel=n,acc=d['acc'][v][0],row=target,method=k,active=int(e.sum()),weak=int((v&(y==0)).sum()),
       active_found=int((hit[k]&e).sum()),weak_found=int((hit[k]&v&(y==0)).sum()),first=int(((rank[k]==1)&e).sum()),
       reciprocal=np.sum(1./rank[k][e&hit[k]])))
  if label not in ('screened','other_queries','hard'):continue
  r=mask[d['report_pair']]
  groups=dict(compound=d['query_group'],scaffold=d['scaffold_group'],
   study=union_blocks(nq,q[d['report_pair'][r]],d['report_doc'][r],np.ones(nq,bool)),
   target=union_blocks(nq,q[mask&(y==1)],t[mask&(y==1)],np.ones(nq,bool)))
  for a,b in pairs:
   diff=vals[a]-vals[b]
   for mode,blocks in groups.items():
    if label!='screened'and mode in ('compound','scaffold'):continue
    ci=paired_ci(diff,ok,blocks,81310,iterations=1499 if mode!='compound'else 999)
    cis.append(dict(panel=n,group=label,method=a,control=b,delta=np.mean(diff[ok]),unit=mode,**ci))
   for sign in [0,1]:
    mask1=mask&(y==sign)
    gain=(hit[a]&~hit[b]&mask1);lost=(hit[b]&~hit[a]&mask1)
    cost.append(dict(panel=n,group=label,method=a,control=b,sign=sign,added=int(gain.sum()),lost=int(lost.sum()),
      added_targets=len(np.unique(t[gain])),lost_targets=len(np.unique(t[lost]))))
  stamp(n,label,'finished',int(ok.sum()))
 root=F/'cross_assay';files=[]
 for k,data in [('summary',summaries),('interval',cis),('per_target',per_target),('changes',cost)]:
  p=root/('audit_'+k+'_'+n+'.tsv');table(p,data);files.append(p)
 done(tag,files,source=sha(Path(__file__)),mode='Independent Prediction',scope='Exploratory development after model selection')
if __name__=='__main__':
 for k in ('offaxis','supported_late'):run(k);gc.collect()
