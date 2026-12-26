"""Verify consensus and model receipts and score fixed development policies.

No training dependency. Test labels reside only in the local signed evaluators.
"""
from policy_audit18 import *
import set_data18 as sm
import set_rank18 as sr
import numpy as np
import argparse,gc,os,json
from pathlib import Path
BASESET=BASE/'remote/publication/setmodel'
DEST=OUT/'set_results'
ORDER=('attention','direct','balanced','pooled')
KEYS=tuple('set_'+k for k in sr.RULES)

def signature():
 os.environ['AIGIS_X18_SCOPE']='publication'
 m=sm.authority()
 assert tuple(m)==NAMES
 return m

def identifiers(meta,name):
 m=meta[name];n=m['n']
 f=sm.INPUT/(name+'.npz')
 assert sha(f)==m['hash']
 pack=load(f,'back','direct',*(['fold']if name in HELD else[]))
 base=sm.baseline(meta,name,pack,np.arange(n))
 chem=sm.ARCH/f'admission/chem_{name}.npz'
 assert sha(chem)==m['chemistry']
 z=load(chem,'ids','features')
 raw=z['ids'];alive=z['features'][:,:,0]>0
 assert raw.shape==alive.shape==(n,24)
 del z
 all_ids=np.full((n,sm.L),-1,'i2')
 first=0
 for entry,size,h in m['blocks']:
  p=sm.ARCH/'seats'/name/entry
  assert sha(p)==h
  seats=load(p,'ids')['ids']
  assert seats.shape==(size,24)
  sl=slice(first,first+size)
  prev=(seats[:,:12,None]==raw[sl,None,:]).any(1)
  all_ids[sl,:24]=seats
  all_ids[sl,24:]=np.where(alive[sl]&~prev,raw[sl],-1)
  unique=np.sort(np.where(all_ids[sl]<0,AXIS+np.arange(sm.L),all_ids[sl]),1)
  assert (np.diff(unique,axis=1)>0).all()
  assert ((base[sl,:,None]==all_ids[sl,None,:]).sum(2)==1).all()
  first+=size
 assert first==n
 return all_ids,base,pack

def validated_roster(meta,name):
 s=build(name)
 ids,base,pack=identifiers(meta,name)
 assert s.source==meta[name]['source']
 sm.same(s.back,pack['back']);sm.same(s.direct,pack['direct'])
 if name in HELD:sm.same(s.fold,pack['fold'])
 return s,ids,base


def signed_run(root,slot,m):
 path=root/f'slot{slot:02d}'
 card=path/'ready.json';r=sm.load(card);spec=r['spec'];c=spec['config']
 rep,arm=divmod(slot-1,24);block,fold=divmod(arm,6)
 assert 1<=slot<=48 and c['slot']==slot and c['method']==ORDER[block]and c['rep']==rep and c['fold']==fold
 assert c['seed']==70331+fold*59+rep*1531 and spec['manifest']==sm.CERT
 assert c['epochs']==len(r['history'])==[12,14,14,12][block]
 assert set(spec['scripts'])=={'set_worker18.py','set_data18.py','set_model18.py','set_rank18.py'}
 assert all(sha(H/k)==v for k,v in spec['scripts'].items())
 assert list(sr.RULES)==r['rules']
 target=HELD if fold<5 else sm.TEST
 assert tuple(v['name']for v in r['scores'])==target
 files=set(['fitted.pt','resume.pt']+[name+end+'.npz'for name in target for end in ('','_logits')])
 assert files==set(r['files'])
 for item in r['scores']:
  n=item['name']
  assert sha(path/(n+'.npz'))==r['files'][n+'.npz']
 assert [e['epoch']for e in r['history']]==list(range(1,c['epochs']+1))
 assert len(set(e['seen']for e in r['history']))==1
 assert np.isfinite([e['loss']for e in r['history']]).all()
 expected=0;seen=[];held=[]
 for j,name in enumerate(HELD):
  f=sm.INPUT/(name+'.npz');assert sha(f)==m[name]['hash']
  x=load(f,'fold','component');a=x['fold']!=fold
  z=r['checks'][j]
  assert z['panel']==name and z['train']==int(a.sum()) and z['veto']==int((~a).sum())
  assert z['hash']==sm.stamp(np.flatnonzero(a).astype('i4'))
  expected+=int(a.sum())
  seen.append(x['component'][a]);held.append(x['component'][~a])
 assert not np.intersect1d(np.concatenate(seen),np.concatenate(held)).size
 assert r['history'][0]['seen']>=expected
 return path,r,dict(slot=slot,method=c['method'],seed=c['seed'],fold=fold,rep=rep,ntrain=expected,
   effective=r['history'][0]['seen'],epochs=len(r['history']),job=r['job'],elapsed=r['elapsed'],
   device=spec['device'],sha=sha(card),fit=r['files']['fitted.pt'],last_epoch=r['files']['resume.pt'])

def verify_scores(s,m,ids,base,item):
 path,r,run=item
 fold=run['fold'];name=s.name
 fn=path/(name+'.npz')
 info=next(z for z in r['scores'] if z['name']==name)
 ix=np.flatnonzero(s.fold==fold)if name in HELD else np.arange(s.n)
 assert (name in HELD)==(fold<5)
 x=load(fn)
 assert str(x['source_sha'])==s.source and str(x['axis_sha256'])==FULL and str(x['input_sha'])==m[name]['hash']
 sm.same(x['index'],ix);sm.same(x['query_origin'],s.back[ix])
 assert list(x['names'])==list(sr.RULES)
 assert sm.stamp(x['index'])==info['index'] and info['n']==len(ix)>0
 assert sm.stamp(ids[ix])==str(x['ids_sha'])and sm.stamp(base[ix])==str(x['breadth_sha'])
 alltop=x['top']
 assert alltop.shape==(len(sr.RULES),len(ix),10)and sm.stamp(alltop)==info['top']
 assert alltop.dtype==np.int16 and alltop.min()>=0 and alltop.max()<AXIS
 assert (np.diff(np.sort(alltop,axis=2),axis=2)>0).all()
 for j in range(0,len(ix),768):
  q=slice(j,j+768)
  assert (alltop[:,q,:,None]==ids[ix[q]][None,:,None,:]).any(-1).all()
 on=s.direct[base[ix]]
 for k in ('same_roles','protect_direct','protect_transfer'):
  chosen=alltop[sr.RULES.index(k)]
  sm.same(s.direct[chosen],on)
  if k=='protect_direct':sm.same(chosen[on],base[ix][on])
  if k=='protect_transfer':sm.same(chosen[~on],base[ix][~on])
 return ix,alltop

def complete_panel(s,m,ids,base,items):
 seen=np.zeros(s.n,'i1')
 alltop=np.empty((len(sr.RULES),s.n,10),'i2')
 for it in items:
  ix,top=verify_scores(s,m,ids,base,it)
  seen[ix]+=1;alltop[:,ix]=top
 assert (seen==1).all()
 return alltop

def subpanels(s,wide=False):
 out={PRIMARY(s.name):s.scopes[PRIMARY(s.name)]}
 if s.name in HELD:
  out['held_only']=s.scopes['held_only']
  out['direct_only']=s.scopes['direct_only']
  out['both_positive']=s.scopes['both_positive']
  out['dual_study']=dual_active(s)
  if wide:out['both_banks_unseen']=exposures.panels(s)['both_banks_unseen']
 elif s.name==SUP:
  out['exact']=s.scopes['exact'];out['novel']=s.scopes['novel']
 elif s.name=='offaxis':
  out['exclude_grant']=s.scopes['exclude_grant']
  out['absent_and_novel']=exposures.chronology(s)['absent_and_novel']
 return {k:v for k,v in out.items()if v.any()}

def metrics(s,policy,v,sub,tag):
 r=sc._pair_rank(v,s.q,s.t)
 rows=[]
 for key,keep in sub.items():
  q=s.q[keep];y=s.y[keep];t=s.t[keep]
  valid=level(s.n,q)>0 if key!='all'else np.ones(s.n,bool)
  row=quick(s,v,r[keep],q,t,y,key,valid)
  active=(y==1);support=s.direct[t]
  d=level(s.n,q[active&support]);u=level(s.n,q[active&~support])
  dhit=level(s.n,q[active&support&(r[keep]>0)])
  uhit=level(s.n,q[active&~support&(r[keep]>0)])
  row.update(model=tag,policy=policy,dual=int(((d>0)&(u>0)).sum()),both_hits=int(((dhit>0)&(uhit>0)).sum()))
  rows.append(row)
 return rows

def summarize(s,baselines,alltop,sub,tag):
 result=[]
 for key,v in baselines.items():
  result.extend(metrics(s,key,v,sub,'baseline'))
 for policy,v in zip(KEYS,alltop):
  result.extend(metrics(s,policy,v,sub,tag))
 return result


def preview(item,s,m,ids,base):
 ix,z=verify_scores(s,m,ids,base,item)
 ixq=np.zeros(s.n,bool);ixq[ix]=True
 key=PRIMARY(s.name)
 keep=s.scopes[key]&ixq[s.q]
 q=s.q[keep];t=s.t[keep];y=s.y[keep]
 loc=np.full(s.n,-1,'i4');loc[ix]=np.arange(len(ix))
 result=[]
 for policy,v in [('breadth',base[ix]),*zip(KEYS,z)]:
  r=sc._pair_rank(v,loc[q],t)
  measures=sc._query_metrics(s.n,q,y,r)
  active=measures['active']>0
  result.append(dict(panel=s.name,slot=item[2]['slot'],scope=key,policy=policy,n=len(ix),positive=count(active),
     map=sc._avg(measures['map10_all'][active]),A10=count((r>0)&(y==1)),W10=count((r>0)&(y==0))))
 return result

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--root',type=Path,default=BASESET)
 ap.add_argument('--slots',type=int,nargs='+')
 ap.add_argument('--full',action='store_true')
 ap.add_argument('--preflight',action='store_true')
 ap.add_argument('--intervals',type=int,default=0)
 opt=ap.parse_args()
 m=signature()
 if opt.preflight:
  for name in NAMES:
   s,ids,b=validated_roster(m,name)
   result=metrics(s,'breadth',b,subpanels(s,True),'control')
   print(name,str([(v['scope'],round(v['map_all'],5),v['A10'],v['both_hits'])for v in result]))
   del ids,b,s;gc.collect()
  return
 slots=sorted(set(opt.slots or [j for j in range(1,49)if (opt.root/f'slot{j:02d}/ready.json').exists()]))
 if not slots:return stamp('No complete receipts yet')
 runs={slot:signed_run(opt.root,slot,m)for slot in slots}
 results=[];probes=[];source=[]
 groups=[]
 for block in range(0,48,6):
  expected=tuple(block+i for i in range(1,7))
  if set(expected).issubset(slots):groups.append(expected)
 assert not opt.full or len(groups)*6==len(slots)
 for name in NAMES:
  held=name in HELD
  active=[j for j in slots if (j%6>0)==held]
  if not active:continue
  s,ids,b=validated_roster(m,name)
  if not opt.full:
   for j in active:
    probe=preview(runs[j],s,m,ids,b)
    lead=max(probe[1:],key=lambda v:v['map'])
    stamp('Partial',j,s.name,round(probe[0]['map'],6),lead['policy'],round(lead['map'],6),lead['A10'],lead['W10'])
    probes.extend(probe)
  else:
   sub=subpanels(s,True)
   results+=metrics(s,'breadth',b,sub,'baseline')
   for g in groups:
    slots0=g[:-1]if held else[g[-1]]
    values=complete_panel(s,m,ids,b,[runs[j]for j in slots0])
    run=runs[g[0]][2];tag=f"{run['method']}_{run['rep']+1}"
    metrics0=summarize(s,{},values,sub,tag)
    results.extend(metrics0)
    lead=max((r for r in metrics0 if r['scope']==PRIMARY(name)),key=lambda r:r['map_all'])
    stamp(name,tag,lead['policy'],round(lead['map_all'],6),lead['A10'],lead['W10'])
    del values
  del s,ids,b;gc.collect()
 DEST.mkdir(exist_ok=True,parents=True)
 out='set'+'_'.join(f'{g[0]:02d}'for g in groups) if opt.full else'partial'
 tsv(DEST/f'{out}_runs.tsv',[r[2]for r in runs.values()])
 tsv(DEST/f'{out}_scores.tsv',results or probes)
 logjson(DEST/f'{out}_sources.json',dict(code=sha(H/'set_results18.py'),worker=sha(H/'set_worker18.py'),
    projection=sm.CERT,axis=FULL,guard=GATE_SHA,scores=sha(DEST/f'{out}_scores.tsv'),
    runs=sha(DEST/f'{out}_runs.tsv'),slots=slots,full=opt.full))
if __name__=='__main__':main()

