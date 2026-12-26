"""Independent, score-only checks on compact crossed ranking files.

No worker model or raw scores are required here. Class-preserving orders,
receipt hashes, reported metrics, and nomination masks are checked. Raw
prediction identities on the remote filesystem are attested by the worker.
"""
from wide_receipts18 import proof,compare as verify_receipt,REMOTE
from crossed_results18 import *
from crossed_study18 import paired as study_paired
from slate_opportunity18 import GEOMETRY,scopes
from matched_nominations18 import sha_array

NARROW='frozen_12'
RAW='preserve__reference__0'
PRIMARY=('consensus','guarded','composite','relative_mixed','relative','relative_no_sign','relative_guarded')
def key(rule,depth=184,mode='protected'):return f'{rule}__{mode}__{depth}'

def first_twelve(name,s):
 receipts=table(CROSS/'full/receipts.tsv')
 verified=jsonread(CROSS/'full/checks.json')
 assert sha(CROSS/'full/receipts.tsv')==verified['outputs']['receipts']
 initial=np.empty((s.n,10),'i4')
 for cf in range(5):
  m=receipts[(receipts.panel==name)&(receipts['mode']=='family')&(receipts.query_fold==cf)]
  f=REMOTE/f'results/colder/{name}/family/pred{cf}.npz'
  assert len(m)==1 and m.iloc[0].output==sha(f)
  z=load(f,'index','joint_evidence')
  same(z['index'],np.flatnonzero(s.fold==cf))
  initial[z['index']]=z['joint_evidence']
 return initial

def original_roster(name,z,meta):
 evidence=next(x for x in meta['inputs']if x['panel']==name)
 def part(group,tag):
  path=GEOMETRY/f'{group}/{name}.npz'
  assert sha(path)==evidence[tag];return load(path,'ids')['ids']
 ids=np.column_stack((part('slates','base'),part('extras','extra')))
 assert sha_array(ids)==evidence['roster']
 same(z['ids'],ids[:,:12])
 return ids

def verify_inventory(s,z,ids,orders,single):
 base=z['original'];expected=~s.direct[base]
 pairs={}
 for label,top in orders.items():
  rule,method,width=label.split('__')
  depth=int(width)
  if method=='reference':same(top,base)
  else:
   assert depth in (12,160,184)and method in ('protected','diagnostic','transfer_only')
   live=(~s.direct[top])
   if method=='transfer_only':
    assert live.all()
   else:
    same(live,expected);same(top[~expected],base[~expected])
   if method=='diagnostic':
    same(top[~single],base[~single])
    live&=single[:,None]
   for start in range(0,len(top),1024):
    sl=slice(start,start+1024)
    covered=(ids[sl,None,:depth]==top[sl,:,None]).any(2)
    assert covered[live[sl]].all(),(label,start)
   if rule=='retrieved':
    a,b=np.nonzero(expected);same(top[a,b],ids[a,expected.cumsum(1)[a,b]-1])
  sc._top(top,len(top),AXIS)
  pairs[label]=sc._pair_rank(top,s.q,s.t)
 assert RAW in pairs
 return pairs

def verify_report(s,ranks,frame,held,valid):
 claimed=0
 for tag,r in ranks.items():
  method,kind,depth=tag.split('__')
  for label,mask in [('held',held),('single_block',held&valid[s.q])]:
   if label=='held'and kind=='diagnostic':continue
   row=frame[(frame['scope']==label)&(frame['rule']==method)&(frame['mode']==kind)&(frame.depth==int(depth))]
   assert len(row)==1,(tag,label,len(row))
   actual=descriptive(r[mask],s.q[mask],s.t[mask],s.y[mask],s.n)
   record=row.iloc[0]
   assert record.hits10==actual['hits'].sum()and record.weak10==actual['weak'].sum()
   assert record.positive_queries==count(actual['z'])and record.proteins10==count(actual['hits'])
   for k,test in [('MAP','map10'),('recall','recall10'),('hit1','hit1')]:
    assert np.isclose(actual[k],record[test],atol=1e-12,rtol=0),(label,tag,k,test)
   claimed+=1
 return claimed

def assess(name,root,source,meta,link):
 s,z,info=panel(name,False)
 tag=f'wideblocked_{name}';jp=root/f'journal/{tag}.json';receipt=jsonread(jp)
 ids=original_roster(name,z,meta)
 records=[verify_receipt(name,cf,tf,root,source,meta,link)for cf in range(5)for tf in range(4)]
 assert receipt['preparation']==records[0]['preparation']
 assert receipt['models']==[v['receipt']for v in records]
 def committed(rel):
  path=root/rel;assert sha(path)==receipt['files']['publication/'+rel];return path
 f=committed(f'results/wideblocked/{name}/protected.npz')
 frame=table(committed(f'reports/wideblocked/{name}.tsv'))
 anchors=table(committed(f'reports/wideblocked/{name}_anchors.tsv'))
 d=load(f,'axis','source','original','origin','fold','name','supported','single_block','names','top')
 assert str(d['source'])==s.source and str(d['axis'])==FULL and str(d['name'])==name
 same(d['origin'],s.back);same(d['supported'],s.direct);same(d['original'],z['original']);same(d['fold'],s.fold)
 bins=np.zeros((s.n,4),bool);bins[z['q'],z['family'][z['t']]]=True
 single=bins.sum(1)==1;same(d['single_block'],single)
 assert count(single)==receipt['synchronous']
 for record in records:
  cf=record['fold'];tf=record['block']
  obs=anchors[(anchors.fold==cf)&(anchors.block==tf)]
  expectation=source[(source.panel==name)&(source.held_fold==cf)&(source.pfam_block==tf)]
  assert len(obs)==len(expectation)==1
  a,b=obs.iloc[0],expectation.iloc[0]
  assert a.anchor_hash==record['anchor_hash']
  assert a.train==b.train and a.positives==b.positive and a.judged==b.measured and a.selected==b.query_tested_candidates
  assert a.whole==count(single&(s.fold==cf)&bins[:,tf])
 assert len(d['names'])==len(set(d['names']))==receipt['rankings']==len(d['top'])
 orders={str(k):top for k,top in zip(d['names'],d['top'],strict=True)}
 ranks=verify_inventory(s,z,ids,orders,single)
 held=s.scopes['held_only']
 verified=verify_report(s,ranks,frame,held,single)
 ranks[NARROW]=sc._pair_rank(first_twelve(name,s),s.q,s.t)
 base_keys=[key(x)for x in PRIMARY]
 prefixrank=sc._pair_rank(ids,s.q,s.t)
 scopes0=scopes(s,(prefixrank>0)&(prefixrank<=12))
 rows=[];papers=[];summaries=[];effects=[]
 held_rankings=[k for k in orders if '__protected__'in k]
 direct=s.direct[s.t]
 for k in held_rankings+[NARROW]:
  same(ranks[k][direct],ranks[RAW][direct])
 fixed_slots=s.direct[z['original']]
 held_r=s.scopes['held_only']
 retention=dict(panel=name,methods=len(held_rankings)+1,n=s.n,queries=count(fixed_slots.any(1)),slots=count(fixed_slots),
     active=count(direct&(s.y==1)),weak=count(direct&(s.y==0)),pairs=count(direct),
     A10=count(direct&(s.y==1)&(ranks[RAW]>0)),W10=count(direct&(s.y==0)&(ranks[RAW]>0)),
     A1=count(direct&(s.y==1)&(ranks[RAW]==1)),W1=count(direct&(s.y==0)&(ranks[RAW]==1)),
     held_slots=int((~fixed_slots).sum()),exact=True)
 assert np.array_equal(held_r,~direct)
 stamp('Protected',retention)
 important={(key(rule,d),ref) for rule in ('relative_no_sign','consensus','composite','relative_mixed')
    for d,ref in ((12,RAW),(12,NARROW),(184,key(rule,12)))}
 important.update({(key('relative_no_sign',160),key('relative_no_sign',12)),(key('relative_no_sign'),key('relative_no_sign',160))})
 for title,keep in [('held',held),('synchronous',held&single[s.q]),('mixed',s.scopes['all']),('coactive',dual_active(s)),
                    ('both_banks',scopes0['both_banks']),('no_prefix_positive',scopes0['no_prefix_positive'])]:
  choices=[]
  if title=='held':
   choices+=[(k,RAW)for k in held_rankings]
   choices+=[(k,NARROW)for k in base_keys]
   for rule in PRIMARY:
    choices.extend([(key(rule,184),key(rule,12)),(key(rule,184),key(rule,160)),(key(rule,160),key(rule,12)),(key(rule,12),NARROW)])
   choices.extend([(key('relative'),key('active')),(key('relative_mixed'),key('relative_no_sign')),
                   (key('relative_guarded'),key('relative_mixed')),(key('guarded'),key('consensus')),
                   (key('composite'),key('consensus'))])
  elif title=='synchronous':
   for rule in ('consensus','guarded','composite','active'):
    choices.extend([(key(rule,184,'diagnostic'),key(rule)),(key(rule,184,'diagnostic'),RAW)])
  else:
   choices=[(k,ref) for k in base_keys for ref in [RAW,NARROW]]
  need={k:ranks[k]for pair in choices for k in pair}
  studied=macro_paper(s,need,keep)
  for method,ref in choices:
   extra=title=='held'and ((method in base_keys and ref in (RAW,NARROW,key('active')))or(method,ref)in important)
   row,items,_=compare(s,title,method,ref,keep,ranks[method],ranks[ref],2400,extra)
   if extra:effects.extend(items)
   row.update(study_delta=studied[method]-studied[ref],study_AP=studied[method])
   rows.append(row)
   if title=='held'and ((method in (key('consensus'),key('composite'),key('relative_mixed'),key('relative')) and ref in (RAW,NARROW,key('active'))) or (method,ref)in important):
    papers.append(study_paired(s,keep,method,ref,ranks[method],ranks[ref],title))
  stamp(name,title,'verified',len(choices),'paired contrasts')
 for method in base_keys+[key('relative_no_sign',12),key('relative_no_sign',160)]:
  recovered=held&(s.y==1)&(ranks[method]>0)
  weak=held&(s.y==0)&(ranks[method]>0)
  previous=held&(s.y==1)&(ranks[NARROW]>0)
  stages=[('original12',prefixrank<=12),('additional148',(prefixrank>12)&(prefixrank<=160)),('extra24',prefixrank>160)]
  assert not np.any((weak|recovered)&(prefixrank==0))
  for label,part in stages:
   match=part&(prefixrank>0)
   summaries.append(dict(panel=name,method=method,stage=label,
     A10=count(recovered&match),W10=count(weak&match),gain_A=count(recovered&match&~previous),lost_A=count(previous&match&~recovered),
     active_targets=len(np.unique(s.t[recovered&match]))))
 proof0=dict(panel=name,preparation=receipt['preparation'],models=receipt['models'],journal=sha(jp),checks=verified,
  rankings=receipt['rankings'],job=receipt['job'],release=receipt['release'],files=receipt['files'])
 return rows,papers,summaries,proof0,retention,effects

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=REMOTE)
 parser.add_argument('--probe',choices=HELD)
 opt=parser.parse_args();source,meta=proof()
 link=sha(REG/'geometry/align/links.npz')
 contrasts=[];docs=[];stages=[];proofs=[];direct=[];targets=[]
 for name in ([opt.probe]if opt.probe else HELD):
  rows,papers,summary,receipt,retained,effects=assess(name,opt.root,source,meta,link)
  direct.append(retained);targets+=effects
  contrasts+=rows;docs+=papers;stages+=summary;proofs.append(receipt);gc.collect()
 if opt.probe:
  for row in contrasts:
   if row['scope']=='held'and row['method'].startswith('relative_no_sign')and row['comparator']in(RAW,NARROW,key('relative_no_sign',12)):
    stamp(row['method'],row['comparator'],{k:row[k]for k in ('MAP','delta','lo','hi','dA','dW','macro_change','macro_lo','macro_hi','study_delta','improved','regressed')},
        row.get('max_ap_target',''),row.get('without_target',''))
  for row in stages:
   if row['method'].startswith('relative_no_sign'):stamp(row)
  return
 data={'contrasts':contrasts,'studies':docs,'stages':stages,'direct':direct,'targets':targets};files={}
 for kind,records in data.items():
  path=H/f'wide_orders_{kind}.tsv';sc._save(path,records);files[kind]=sha(path)
 logjson(H/'wide_orders_sources.json',dict(inputs=sha(H/'wide_audit_inputs.json'),code=sha(Path(__file__)),
    receipt_code=sha(H/'wide_receipts18.py'),axis=FULL,guard=GATE_SHA,source=proofs,files=files))
if __name__=='__main__':main()
