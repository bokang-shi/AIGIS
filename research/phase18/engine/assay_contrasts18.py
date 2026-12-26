"""Assay-conditioned ordering versus the earlier integrated order.

Freeze identical full-proteome proposals from the biological branch. Compare
with and without confidence-based allocation. Including explicit nulls for
target prevalence and for a sign-reversed compound deviation.
"""
from assay_audit18 import *
from collections import defaultdict
STUDY='02a2e89223c67ba927c736d4a6ae8b35a308f22e463ed6d98656ffef2ab1ffd1'
REG='43667eb8a85fc7c76ece0dce43a748915241ab7c967900a5b3a96f9334f06516'
def support():
 h=B/'study.npz';g=R/'registry/date/deploy/common_training.npz'
 assert sha(h)==STUDY and sha(g)==REG
 mask=read(g,'tr')['tr'];full=common_axis(A/'full');ax=full['legacy_to_row']
 assert str(full['axis_sha256'])=='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
 d=read(h,'i','t')
 q=d['i'][mask];t=ax[d['t'][mask]]
 assert len(mask)==328497 and len(np.unique(q))==238471 and len(np.unique(t))==1593 and t.min()>=0
 keys=np.unique(q.astype('i8')*20429+t)
 return np.bincount(keys%20429,minlength=20429)
def boot(d,n,b,seed=513,iters=1999):
 g,ix=np.unique(b[n>0],return_inverse=True);ix=ix.ravel()
 x=np.bincount(ix,weights=d[n>0]);y=np.bincount(ix,weights=n[n>0])
 z=np.random.default_rng(seed);v=[]
 for i in range(0,iters,100):
  cols=z.integers(len(y),size=(min(100,iters-i),len(y)),dtype='i4')
  v.extend(x[cols].sum(1)/y[cols].sum(1))
 lo,hi=np.quantile(v,[.025,.975]);v=(x.sum()-x)/(y.sum()-y).clip(1)
 return dict(blocks=len(g),delta=x.sum()/y.sum(),lo=lo,hi=hi,leave_block_min=v.min(),leave_block_max=v.max())
def run(name,count):
 tag='assay_effects_'+name
 if (J/(tag+'.json')).is_file():verified(tag);return
 d,keep,orders=packs(name)
 q,t,y=d['q'],d['t'],d['y']==1;n=len(d['query_group'])
 roles={'all':keep};freq=count[t]
 if name=='supported_late':
  assert freq[keep].min()>0
  roles.update(rare=keep&(freq<=50),mid=keep&(freq>50)&(freq<=500),common=keep&(freq>500))
 else:
  assert freq[keep].max()==0
  roles.update(exclude_top_receptor=keep&~np.isin(q,q[d['acc']=='Q08211']),
    exclude_three=keep&~np.isin(q,q[np.isin(d['acc'],['Q08211','Q96QP1','O00411'])]))
 pairs=[('strict_all_base','native_all_base'),('strict_all_prior_sure','native_all_base'),
   ('strict_all_prior_sure','strict_all_base'),('main_sign_prior_sure','native_all_base'),
   ('main_all_prior_sure','native_all_base'),('all_projection_toward','all_projection_static'),
   ('all_projection_toward','all_projection_reversal'),('strict_all_prior_sure','breadth')]
 if name=='supported_late':pairs.extend([('strict_restricted','native_restricted'),('strict_restricted','chemical')])
 report=[];more=[]
 for scope,mask in roles.items():
  r=mask[d['report_pair']]
  study=union_blocks(n,q[d['report_pair'][r]],d['report_doc'][r],np.ones(n,bool))
  def incidence(v):return np.bincount(q[v],minlength=n)
  npos=incidence(mask&y);nweak=incidence(mask&~y)
  if not npos.sum():continue
  measures={}
  for k in sorted(set(item for p in pairs for item in p)):
   x=orders[k];summary,ap,okay=performance(d,mask,x)
   hit=(x[q]==t[:,None]);top1=incidence(hit[:,0]&y&mask);found=hit.any(1);act=incidence(found&y&mask)
   bad=incidence(found&~y&mask)
   measures[k]=dict(ap=ap,hit1=top1,recall=act/npos.clip(1),recovered=act,returned_weak=bad)
   more.append(dict(panel=name,group=scope,arm=k,**summary))
  if scope=='all'and name=='offaxis':assert np.allclose(measures['strict_all_base']['ap'],measures['native_all_base']['ap'])
  for left,right in pairs:
   for m in measures[left]:
    a,b=measures[left][m],measures[right][m]
    u=npos if m=='recovered'else nweak if m=='returned_weak'else okay
    if u.sum()==0:continue
    report.append(dict(panel=name,group=scope,arm=left,reference=right,metric=m,denominator=int(u.sum()),
      added=float(np.maximum(a-b,0).sum()),removed=float(np.maximum(b-a,0).sum()),**boot(a-b,u,study)))
  stamp(name,scope,len(report))
 a=F/'cross_assay'/('effects_'+name+'.tsv');b=a.with_name('support_'+name+'.tsv')
 table(a,report);table(b,more)
 done(tag,[a,b],source=sha(Path(__file__)),study=STUDY,training=REG,counts='distinct historical molecules including ambiguous labels',
  inputs=[sha(J/(prefix+name+'.json'))for prefix in ['assay_merge_','assay_audit_']])
if __name__=='__main__':
 assert LOCAL and SCOPE=='publication';x=support()
 for k in ['offaxis','supported_late']:run(k,x)
