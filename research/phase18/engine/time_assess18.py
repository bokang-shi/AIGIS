"""Exposure-aware molecular nominations on exactly the eligible panel.

The larger universe is assessed at equal counts of *unfamiliar* offers,
and also by exchange at the positions won in the complete competition.
"""
from metric_light18 import *
from assay_audit18 import paired_ci,union_blocks
from metric_policy18 import exchange,top
from field_policy18 import ranks
import gc
def sources(name):
 rec=verified('time_nominate_'+name)
 d,keep,ix=panel(name);p=read(O/'timeline'/('slate_'+name+'.npz'))
 assert np.array_equal(ix,p.pop('origin'))
 prior=read(O/'cross_assay'/('integrated_'+name+'.npz'),'origin','strict_all_base','strict_all_prior_sure','strict_all_prior')
 assert np.array_equal(prior.pop('origin'),ix)
 known=read(A/'date/deploy/common.npz','group')['group']==2
 z=O/'field_orders'/name/'integrated_rare_tree_5_all_effect.npz'
 note=verified('field_check_'+name+'_integrated_rare_tree_5_all_effect',False)
 assert note['files'][str(z.relative_to(R))]==sha(z)
 b=read(z,'origin','handoff')
 assert np.array_equal(b['origin'],ix)
 for k,x in prior.items():prior[k]=exchange(x,known,b['handoff'])
 return d,keep,ix,p,prior,known,rec
def alternatives(z,method,known,standard):
 # Preserve all supported positions with the same familiar order. Each
 # change below is confined to positions already assigned to discoveries.
 early=~known[z];body=top(np.column_stack([np.where(early,z,-1),standard]))
 v=method[:,:10]
 yield 'replace',exchange(z,~known,v)
 yield 'consensus',exchange(z,~known,ranks(body,v,.57))
 yield 'align',exchange(z,~known,ranks(body,v,.37))
 candidates=v[:,:2]
 # A single unseen rescue slot halfway down the unfamiliar list.
 novel=~(body[:,None]==candidates[:,:,None]).any(2)
 j=np.where(novel.any(1),novel.argmax(1),0)
 target=np.where(novel.any(1),candidates[np.arange(len(j)),j],-1)
 yield 'rescue',exchange(z,~known,top(np.column_stack([body[:,:3],target,body[:,3:]])))
def run():
 name='offaxis';tag='time_assess'
 if (J/(tag+'.json')).exists():verified(tag);return
 d,keep,ix,p,prior,known,rec=sources(name)
 assert len(ix)==2951 and np.array_equal(ix,np.arange(len(ix)))
 q,t,y=(d[k]for k in ('q','t','y'));active=(y==1)
 qrm=q[d['acc']=='Q08211']
 masks=dict(all=keep,no_leader=keep&~np.isin(q,qrm),hard=keep&population(name)[1]['hard'])
 hits=[];results=[];effects=[]
 r=keep[d['report_pair']];n=len(ix)
 blocks=union_blocks(n,q[d['report_pair'][r]],d['report_doc'][r],np.ones(n,bool))
 def summarize(k,seat,rule,s):
  assert s.shape==(n,10)and s.min()>=0
  if seat!='unfamiliar_only':
   a=prior[seat];legal=known[a]
   assert np.array_equal(known[s],legal)and np.array_equal(a[legal],s[legal])
  else:assert not known[s].any()
  for group,m in masks.items():
   v,ap,valid=performance(d,m,s)
   match=m&active;den=np.bincount(t[match],minlength=len(known))
   recovered=match&(s[q]==t[:,None]).any(1)
   qty=np.bincount(t[recovered],minlength=len(known))
   macro=np.mean(qty[den>0]/den[den>0])
   results.append(dict(name=k,seat=seat,rule=rule,scope=group,**v,macro=macro))
   meta=(seat,group);control='shared_static' if seat=='unfamiliar_only'else 'unchanged'
   if k==control:baselines[meta]=ap
   elif group=='all'and k in ('shared','closed_shared','closed_static','closed_reverse','closed_shuffle','biology','linked','time_interaction','time_conditional'):
    delta=ap-baselines[meta]
    ci=paired_ci(delta,valid,blocks,5471,989)
    effects.append(dict(name=k,seat=seat,rule=rule,scope=group,control=control,delta=np.mean(delta[valid]),**ci))
 baselines={}
 for k in ['shared_static']+[k for k in p if k!='shared_static']:
  v=p[k];assert not known[v].any()and np.all(np.diff(np.sort(v,axis=1),axis=1)>0)
  summarize(k,'unfamiliar_only','raw',v[:,:10])
  for dep in (1,5,10,50,184):
   hit=keep&(v[q,:dep]==t[:,None]).any(1)
   for a in (True,False):
    take=keep&(active==a)
    den=np.bincount(t[take],minlength=len(known));qty=np.bincount(t[hit&take],minlength=len(known))
    found=np.unique(t[hit&take])
    hits.append(dict(name=k,k=dep,active=int(a),n=den.sum(),hit=qty.sum(),receptors=len(found),possible=int((den>0).sum()),
      macro=np.mean(qty[den>0]/den[den>0]),leader=int(qty.max()),outside_leader=int((hit&take&~np.isin(q,qrm)).sum())))
 for seat,z in prior.items():
  summarize('unchanged',seat,'constant',z)
  for name,v in p.items():
   for rule,s in alternatives(z,v,known,p['standard'][:,:10]):summarize(name,seat,rule,s)
 # Changing the identities of unobserved receptors cannot alter MAP or
 # either late count in the supported cohort while every familiar seat is
 # fixed. Check this property numerically for each proposed ranking.
 d,m,idx,values,plates,kn,rec2=sources('supported_late')
 assert np.array_equal(kn,known)and known[d['t'][m]].all()
 assert all(not known[h].any() for h in values.values())
 matches=[]
 full=np.tile(np.arange(10,dtype='i4'),(len(d['query_group']),1))
 for seat,a in plates.items():
  full[idx]=a
  ref,ap,_=performance(d,m,full)
  for k,v in values.items():
   # Matched known masks prove all four variants preserve eligible hits.
   x=exchange(a,~known,v[:,:10]);full[idx]=x
   s,b,_=performance(d,m,full)
   assert s==ref and np.array_equal(ap,b)
   matches.append(dict(name=k,seat=seat,**s))
 files=[]
 for label,tab in [('nominations',hits),('competition',results),('comparisons',effects),('matched',matches)]:
  path=F/'timeline'/('molecule_'+label+'.tsv');table(path,tab);files.append(path)
 done(tag,files,source=sha(Path(__file__)),inputs=[rec['files'],rec2['files']],protocol='paired, discovery seats fixed')
if __name__=='__main__':run()
