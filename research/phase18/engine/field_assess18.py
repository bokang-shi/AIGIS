"""Paired assessment of held-out predictions. Labels enter after inference.
Rows, admissibility, background support, controls and denominator are unchanged.
"""
from metric_light18 import *
from assay_contrasts18 import support,boot,union_blocks,paired_ci
from field_policy18 import alternatives,trees,fusion,allocate,controller
from metric_policy18 import exchange
import argparse,gc
TREE=('direct','retrieval','rank','exposure','sign','shuffle','rare','potency','broad')
PANEL='88645f76572a883e5c03a8dbddcba53699ad7ddfb130ed533c93d3d9328536ec'
def registration(n,ix,known,prior):
 p=R/'fixed/series'
 if n=='supported_late':
  f=p/'registered/evaluation/registered_5_orders.npz';assert sha(f)==PANEL
  roles=read(f,'panel_mixture')['panel_mixture']
 else:
  f=p/'offaxis_panel.npz'
  assert sha(f)=='a4d56c83caf385c9564c4ddc6ae1afa959dbd0b63b226b3cc748a4bce7bea9f2'
  a=read(f,'legacy','origin','safe');roles=a['legacy'];assert a['safe'].all()
  assert np.array_equal(a['origin'],np.arange(2951))
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fixed'))
 import series_reception18 as sr
 source=p/'series18.npz'
 m=read(source,'row','eligible')
 axis=m['row'];assert np.array_equal(axis,read(A/'full/axis.npz','legacy_to_row')['legacy_to_row'])
 allowed=np.zeros_like(known);allowed[axis[m['eligible']&(axis>=0)]]=True;allowed&=known
 assert allowed.sum()==1353
 c=sr.apply(prior,roles[ix],axis,known,allowed)
 return {'registered':c['protected']},{p.name:sha(p)for p in (source,f)}
def reference(name,ix,known):
 k=O/'cross_assay'/('integrated_'+name+'.npz');z=verified('assay_merge_'+name,False)
 assert sha(k)==z['files'][str(k.relative_to(R))]
 values=read(k,'origin','strict_restricted','main_restricted','native_restricted','strict_all_base','strict_all_prior_sure',
   'strict_all_prior','main_sign_prior_sure')
 assert np.array_equal(values.pop('origin'),ix)
 out,log=registration(name,ix,known,values['strict_restricted'])
 values.update(out)
 for key,b in values.items():
  if key.endswith('restricted')or key=='registered':assert known[b].all()
 log.update(assay=sha(k))
 return values,log
def field_packet(mode,name,journal,epoch=14):
 k=mode if mode[-1].isdigit()else mode+'_55001'
 f=O/'field_scores'/k/(name+'.npz')
 rec=verified('field_fit_'+k,False);assert rec['files'][str(f.relative_to(R))]==sha(f)
 journal[k]=rec['files'][str(f.relative_to(R))]
 tag='heads'+str(epoch);gate='group'+str(epoch)
 p=read(f,'ids','base','origin',tag,gate)
 assert np.array_equal(p['origin'],np.arange(len(p['ids'])))
 return p['ids'],p['base'],p[tag],p[gate]
def tree_packet(name,ix,journal):
 out={};r=R/'remote/publication'
 for step,k in enumerate(TREE):
  key='field_tree_'+k
  rec=load(r/'journal'/(key+'.json'))
  rel='publication/results/field_trees/'+k+'/'+name+'.npz'
  f=r.parent/rel;assert sha(f)==rec['files'][rel];journal[key]=sha(f)
  d=read(f);assert np.array_equal(d['origin'],np.arange(len(d['ids'])))
  if step==0:ids,base=d['ids'][ix],d['base'][ix]
  else:assert np.array_equal(d['ids'][ix],ids)and np.array_equal(d['base'][ix],base)
  out[k]=d['head'][ix,:,-1].astype('f')
 return ids,base,out
def proposals(mode,epoch,ix,known,ref,journal,name):
 near=ref['strict_restricted'];series=ref.get('registered')
 data=None;models=mode.split('+');h=None
 if 'tree'in models:
  ids,base,data=tree_packet(name,ix,journal)
  models.remove('tree')
  if not models:return trees(ids,base,data,near),None
 raw=None
 for number,m in enumerate(models):
  key=m.split('@')
  i,b,u,g=field_packet(key[0],name,journal,int(key[1])if len(key)>1 else epoch)
  if not number and data is None:ids,base=i[ix],b[ix]
  assert np.array_equal(ids,i[ix])and np.array_equal(base,b[ix])
  if not number:
   h=u[ix].astype('f');group=g[ix].astype('f')
  else:h+=u[ix];group+=g[ix]
  del i,b,u,g
 assert known[ids].all()and np.diff(np.sort(ids,axis=1),axis=1).min()>0
 h/=len(models);group/=len(models)
 if data is None and len(models)==1:
  orders=alternatives(ids,base,h,group,near,models[0].startswith('native'))
 else:orders=fusion(ids,base,h,group,near,data,series)
 ok=np.array([3,1,3,0,len(h)-1])
 if data is None and len(models)==1:
  again=alternatives(ids[ok],base[ok],h[ok],group[ok],near[ok],models[0].startswith('native'))
 else:
  d2=None if data is None else {k:v[ok]for k,v in data.items()}
  again=fusion(ids[ok],base[ok],h[ok],group[ok],near[ok],d2,None if series is None else series[ok])
 for k,v in orders.items():assert np.array_equal(v[ok],again[k])
 return orders,controller(h,group,base)
def layouts(ref,known,direct,confidence,full):
 for key,a in ref.items():yield key,a
 for item,v in direct.items():
  assert known[v].all()
  yield item,v
  if not full:continue
  for refname,label in [('strict_all_base','fixed'),('strict_all_prior_sure','sure')]:
   k=ref[refname]
   yield item+'_'+label,exchange(k,known,v)
  if confidence is not None and item in ('balanced','guard','selective','main','handoff','agreement','sparing'):
   for k,a in allocate(ref['strict_all_prior'],known,v,confidence):
    if k!='constant':yield item+'_'+k,a
def assess(mode,epoch,name,count,full=False,detail=False):
 assert SCOPE=='publication'and LOCAL
 label=mode.replace('+','_').replace('@','e')+'_'+str(epoch)+('_all'if full else '')+('_effect'if detail else '')
 tag='field_check_'+name+'_'+label
 if (J/(tag+'.json')).exists():verified(tag);return
 d,keep,ix=panel(name);known=count>0
 assert np.array_equal(known,read(A/'date/deploy/common.npz','group')['group']==2)
 ref,journal=reference(name,ix,known)
 orders,confidence=proposals(mode,epoch,ix,known,ref,journal,name);gc.collect()
 q,t,y=(d[k]for k in ('q','t','y'));n=len(d['query_group'])
 assert np.all(known[t[keep]]==(name=='supported_late'))
 strata={'all':keep}
 if name=='supported_late':
  strata.update(low=keep&(count[t]<=50),middle=keep&(count[t]>50)&(count[t]<=500),high=keep&(count[t]>500))
 else:strata.update(no_leader=keep&~np.isin(q,q[d['acc']=='Q08211']),hard=keep&population(name)[1]['hard'])
 records=[];effects=[];cases={};valid={}
 if detail:
  c=keep[d['report_pair']]
  blocks=union_blocks(n,q[d['report_pair'][c]],d['report_doc'][c],np.ones(n,bool))
  hitA=keep&(y==1);hitW=keep&(y==0)
  nA=np.bincount(q[hitA],minlength=n);nW=np.bincount(q[hitW],minlength=n)
 def evaluate(k,body):
  assert body.shape==(len(ix),10)
  top=np.tile(np.arange(10,dtype='i4'),(n,1));top[ix]=body
  captured=(top[q]==t[:,None]).any(1)
  for key,mask in strata.items():
   if not y[mask].sum():continue
   summary,ap,pos=performance(d,mask,top)
   if key=='all':
    cases[k]=(ap,captured)
    if detail and k in orders:valid[k]=body.astype('i2')
   truth=mask&(y==1)
   den=np.bincount(t[truth],minlength=20429)
   qty=np.bincount(t[truth&captured],minlength=20429)
   records.append(dict(label=label,panel=name,scope=key,method=k,**summary,
      per_protein=np.mean(qty[den>0]/den[den>0]),targets=int((den>0).sum()),
      unfamiliar=int((~known[body]).sum())))
 for k,rank in layouts(ref,known,orders,confidence,full):evaluate(k,rank)
 if detail:
  for item,(ap,capt) in cases.items():
   if item in ref:continue
   ctrl='strict_all_base'if item.endswith('_fixed')else 'strict_all_prior_sure'if item not in orders else 'strict_restricted'
   for base in [ctrl]+(['registered']if item in orders and 'registered'in cases else []):
    prior,old=cases[base]
    row=dict(label=label,panel=name,method=item,control=base)
    ok=nA>0
    if not np.any(capt!=old)and np.array_equal(ap,prior):continue
    ci=paired_ci(ap-prior,ok,blocks,9563,iterations=1799)
    effects.append(dict(**row,endpoint='map10',delta=np.mean((ap-prior)[ok]),**ci))
    for endpoint,total,mask in [('active',nA,hitA),('weak',nW,hitW)]:
     new=mask&capt&~old;lost=mask&old&~capt
     margin=np.bincount(q[new],minlength=n)-np.bincount(q[lost],minlength=n)
     effects.append(dict(**row,endpoint=endpoint,**boot(margin,total,blocks),gain=new.sum(),loss=lost.sum()))
 root=F/'field'/name
 out=root/(label+'.tsv');table(out,records);files=[out]
 if effects:
  p=root/(label+'_paired.tsv');table(p,effects);files.append(p)
 if detail and valid:
  p=O/'field_orders'/name/(label+'.npz');dst=tmp(p)
  with dst.open('wb') as f:np.savez_compressed(f,**valid,origin=ix)
  dst.replace(p);files.append(p)
 done(tag,files,source=sha(Path(__file__)),policy=sha(Path(__file__).with_name('field_policy18.py')),
   setting=mode,epoch=epoch,inputs=journal,panel=LATE[name],late_screened=True)
 def report(k):return k['method']+'=%.6f'%(k['map10'])+'/'+str(k['active_hits'])+'/'+str(k['weak_hits'])
 candidates=[k for k in records if k['scope']=='all'and k['method']in orders]
 stamp(name,label,*map(report,sorted(candidates,key=lambda k:-k['map10'])[:4]))
def main():
 p=argparse.ArgumentParser()
 p.add_argument('models',nargs='+');p.add_argument('--epochs',nargs='+',type=int,default=[14])
 p.add_argument('--arms',nargs='+',choices=list(LATE),default=['supported_late','offaxis'])
 p.add_argument('--full',action='store_true');p.add_argument('--detail',action='store_true')
 args=p.parse_args()
 counts=support()
 for m in args.models:
  for e in args.epochs:
   for n in args.arms:assess(m,e,n,counts,args.full,args.detail);gc.collect()
if __name__=='__main__':main()
