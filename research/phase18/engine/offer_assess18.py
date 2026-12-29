"""Post-fit development comparisons, with the same global axis and eligibility."""
from field_assess18 import reference
from offer_policy18 import decision,positions
from assay_contrasts18 import support,boot,paired_ci,union_blocks
from metric_light18 import *
from metric_policy18 import exchange
import argparse,gc
def original(name,ix,known):
 ref,reg=reference(name,ix,known)
 key='integrated_rare_tree_5_all_effect';tag='field_check_'+name+'_'+key
 f=O/'field_orders'/name/(key+'.npz')
 rec=verified(tag,False)
 assert rec['files'][str(f.relative_to(R))]==sha(f)
 z=read(f,'handoff','origin');assert np.array_equal(z['origin'],ix)
 ref['bridge']=z['handoff'];reg['recent_control']=sha(f)
 return ref,reg
def raw(name,method,epoch,ix,reg):
 total=0
 for m in method.split('+'):
  spec=m.split('@');label=spec[0]+'_33517';e=str(epoch if len(spec)==1 else int(spec[1]))
  path=O/'offer_scores'/label/(name+'.npz')
  r=verified('offer_fit_'+label,False)
  h=sha(path);assert r['files'][str(path.relative_to(R))]==h
  reg[m]=h
  w=read(path,'ids','origin','logits'+e,'query'+e)
  assert np.array_equal(w['origin'],np.arange(len(w['ids'])))
  if total==0:
   ids=w['ids'][ix];values=w['logits'+e][ix].astype('f');gate=w['query'+e][ix].astype('f')
  else:
   assert np.array_equal(ids,w['ids'][ix])
   values+=w['logits'+e][ix];gate+=w['query'+e][ix]
  total+=1;del w
 assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
 return ids,values/total,gate/total
def sign_aware(name,method,epoch,ix,known,ref,reg):
 ids,h,g=raw(name,method,epoch,ix,reg)
 assert known[ids].all()and ids.shape==(len(ix),112)
 restrict=method=='restricted'
 out,z=decision(ids,h,g,ref,restrict=restrict)
 take=np.array([5,2,1,7,5,len(ids)-1])
 v,b=decision(ids[take],h[take],g[take],{k:u[take]for k,u in ref.items()},restrict=restrict)
 np.testing.assert_allclose(z[take],b,atol=1.e-6)
 for k,y in v.items():
  assert np.array_equal(out[k][take],y)and known[out[k]].all()
 return out,z,ids
def evaluate(name,method,epoch,counts,detail=False):
 label=method.replace('+','_').replace('@','e')+'_'+str(epoch)+('_paired'if detail else'')
 tag='offer_assess_'+name+'_'+label
 if (J/(tag+'.json')).exists():verified(tag);return
 d,keep,ix=panel(name);known=counts>0;n=len(d['query_group'])
 ref,proof=original(name,ix,known)
 orders,confidence,ids=sign_aware(name,method,epoch,ix,known,ref,proof)
 q,t,y=[d[k]for k in ('q','t','y')]
 common=name=='supported_late';roles={'all':keep}
 if common:
  roles.update(rare=keep&(counts[t]<=50),middle=keep&(counts[t]>50)&(counts[t]<=500),high=keep&(counts[t]>500))
 else:
  roles.update(no_leader=keep&~np.isin(q,q[d['acc']=='Q08211']),hard=keep&population(name)[1]['hard'])
 r=keep[d['report_pair']]
 groups=union_blocks(n,q[d['report_pair'][r]],d['report_doc'][r],np.ones(n,bool))
 def count(mask):return np.bincount(q[mask],minlength=n)
 info={};result=[];paired=[];roleset={};cases=[]
 change=keep&(y==1);match=keep&(y==0)
 active=count(change);weak=count(match)
 pool=np.full((n,ids.shape[1]),-1,'i2');pool[ix]=ids
 slot=(pool[q]==t[:,None])
 novice=(~slot[:,:64].any(1))&slot[:,64:].any(1)
 old=slot[:,:64].any(1)
 for k,mask in roles.items():
  if not y[mask].sum():continue
  idx=np.flatnonzero(mask&(y==1));den=np.bincount(t[idx],minlength=len(known))
  roleset[k]=(idx,den)
 def assess(key,seat,p,control=None):
  base=np.tile(np.arange(10,dtype='i4'),(n,1));base[ix]=p
  a,ap,ok=performance(d,keep,base)
  hit=keep&(base[q]==t[:,None]).any(1)
  info[key,seat]=ap,hit
  for role,mask in roles.items():
   if role not in roleset:continue
   header=dict(label=label,panel=name,method=key,seat=seat,scope=role)
   perf=a if role=='all'else performance(d,mask,base)[0]
   idx,den=roleset[role]
   found=idx[hit[idx]];got=np.bincount(t[found],minlength=len(known))
   result.append(dict(header,**perf,macro=np.mean(got[den>0]/den[den>0]),
    unique=int((den>0).sum()),first64=int(old[found].sum()),new48=int(novice[found].sum()),
    new48_weak=int((mask&hit&novice&(y==0)).sum()),unknown=int((~known[p]).sum())))
  if not detail or control is None:return
  if key not in ('handoff','specific','guard','balanced','sparing','refine','main','existing','confident','tight'):return
  if seat not in ('direct','fixed','sure','discovery','shield'):return
  trials=[control]
  if seat=='direct':trials.append(('registered','direct'))
  if seat in ('direct','fixed','sure','discovery'):trials.append(('bridge',seat))
  for k,s in trials:
   prior,orig=info[k,s]
   header=dict(label=label,panel=name,method=key,seat=seat,control=k,comparator=s)
   if common and seat=='direct'and key in ('handoff','balanced','guard'):
    for receptor in np.unique(t[keep]):
     of=keep&(t==receptor)
     cases.append(dict(header,row=int(receptor),history=int(counts[receptor]),active=(of&change).sum(),weak=(of&match).sum(),
      moved_active=int((of&change&hit).sum())-int((of&change&orig).sum()),moved_weak=int((of&match&hit).sum())-int((of&match&orig).sum())))
   if np.array_equal(orig,hit)and np.array_equal(prior,ap):continue
   ci=paired_ci(ap-prior,ok,groups,560221,1999)
   paired.append(dict(header,measure='map10',delta=(ap-prior)[ok].mean(),**ci))
   for metric,mask,qty in [('active',change,active),('weak',match,weak)]:
    added=mask&~orig&hit;dropped=mask&~hit&orig
    paired.append(dict(header,measure=metric,gained=int(added.sum()),lost=int(dropped.sum()),
      **boot(count(added)-count(dropped),qty,groups,iters=1999)))
 if common:
  for k in ('strict_restricted','registered','bridge'):assess(k,'direct',ref[k])
 for seat,key in [('sure','strict_all_prior_sure'),('fixed','strict_all_base'),('discovery','strict_all_prior')]:
  p=ref[key];assess('original',seat,p)
  b=exchange(p,known,ref['bridge']);assess('bridge',seat,b)
 if common:
  for k,v in orders.items():assess(k,'direct',v,('strict_restricted','direct'))
 for k,v in orders.items():
  if k not in ('handoff','balanced','main','guard','sparing','specific','refine'):continue
  for seat,b in positions(ref,known,v,confidence):
   parent='fixed'if seat=='fixed'else 'discovery'if seat=='discovery'else 'sure'
   if seat in ('fixed','sure','discovery')and not common:
    base=ref[{'fixed':'strict_all_base','sure':'strict_all_prior_sure','discovery':'strict_all_prior'}[seat]]
    assert np.array_equal(b[~known[base]],base[~known[base]])and np.array_equal(known[b],known[base])
   assess(k,seat,b,('original',parent))
 root=F/'offer_assess'/name
 files=[]
 for rows,suffix in [(result,''),(paired,'_effects'),(cases,'_target')]:
  if rows:
   f=root/(label+suffix+'.tsv');table(f,rows);files.append(f)
 if detail:
  f=O/'offer_orders'/name/(label+'.npz');tmpfile=tmp(f)
  with tmpfile.open('wb')as stream:np.savez_compressed(stream,**{k:v.astype('i2')for k,v in orders.items()},origin=ix,confidence=confidence)
  tmpfile.replace(f);files.append(f)
 done(tag,files,inputs=proof,source=sha(Path(__file__)),policy=sha(Path(__file__).with_name('offer_policy18.py')),
      preset=method,epoch=epoch,axis='reviewed',benchmark=LATE[name],mode='Development Independent Prediction')
 selected=[v for v in result if v['scope']=='all'and v['seat']==('direct'if common else 'shield')and v['method']in orders]
 stamp(label,name,*[(k['method'],round(k['map10'],6),k['active_hits'],k['weak_hits'],k['new48'])for k in sorted(selected,key=lambda x:-x['map10'])[:4]])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('modes',nargs='+')
 p.add_argument('--epochs',type=int,nargs='+',default=[2,4,9]);p.add_argument('--detail',action='store_true')
 p.add_argument('--panels',nargs='+',default=['supported_late','offaxis'])
 opts=p.parse_args();assert LOCAL and SCOPE=='publication';counts=support()
 for mode in opts.modes:
  for epoch in opts.epochs:
   for name in opts.panels:
    evaluate(name,mode,epoch,counts,opts.detail);gc.collect()
