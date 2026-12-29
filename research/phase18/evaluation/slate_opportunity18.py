"""Nomination ceilings for signed 12/160 slates and path scores.

No model imports, optimization or refits. Never open a closed benchmark.
"""
from policy_audit18 import *
import gc
GEOMETRY=REG/'geometry/delivery'
RECORD=OUT/'opportunity'
DEVELOPMENT=('offaxis','offaxis_natural','offaxis_c34_clean',*HELD)
PATHS=('p_complete','aligned_all_sites','aligned_all_random','chemistry_site_role')
FIX='preserve_full_high_both'
def jread(p):return json.loads(p.read_text('utf-8'))
def req(a,b):np.testing.assert_array_equal(a,b)
def signed_asset(s,root):
 path=GEOMETRY/(root+'.npz')
 note=path.with_suffix('.json');m=jread(note)
 tag='registry/geometry/delivery/'+root+'.npz'
 assert m['outputs'][tag]['sha256']==sha(path) and m['outputs'][tag]['size']==path.stat().st_size
 assert m['fit']==s.details['fit']
 ix=m['inputs']
 def guard(required,h):
  same=[k for k in ix if k.endswith(required)]
  assert len(same)==1 and ix[same[0]]['sha256']==h,(root,required)
 guard('evaluation/publication_guard18.npz',GATE_SHA)
 guard(f'journal/seats_{s.name}.json',sha(PUB/f'journal/seats_{s.name}.json'))
 if root.startswith('slates/'):
  guard(f'publication/results/staged/{s.name}.npz',sha(PUB/f'results/staged/{s.name}.npz'))
  assert m['source']==jread(PUB/f'journal/seats_{s.name}.json')['spec']
  assert m['n']==s.n and m['check_ids']==s.n*12 and m['check_mixed']==s.n*20
  assert m['source']['fit']==s.details['fit_sha']and m['source']['source']==s.source
 else:
  for ext in ('npz','json'):
   sub=f'slates/{s.name}.{ext}';guard(sub,sha(GEOMETRY/sub))
  sub=f'routes/{m["fit"]}.npz';guard(sub,sha(GEOMETRY/sub))
  assert m['sampling']['n']==s.n
 fields=['fold','query_origin','axis_sha256','source_sha','fit_sha256']
 fields+=['ids','slot','preserve','receiver'] if root.startswith('slates/')else ['top','strength','support','mode','route_sha256','chemistry_fit','panel','bank']
 if root.startswith('indicators/'):fields+=['ids','score']
 z=load(path,*fields)
 assert str(z['axis_sha256'])==FULL and str(z['source_sha'])==s.source
 assert str(z['fit_sha256'])==sha(REG/f'date/deploy/{m["fit"]}.npz')
 req(z['query_origin'],s.back)
 req(z['fold'],s.fold if s.name in HELD else np.full(s.n,5))
 if not root.startswith('slates/'):
  assert str(z['panel'])==s.name and str(z['bank'])==m['fit'] and str(z['mode'])==m['mode']
  assert str(z['route_sha256'])==sha(GEOMETRY/f'routes/{m["fit"]}.npz')
  assert str(z['chemistry_fit'])==s.details['fit_sha']
  valid=z['top']>=0;req(valid.sum(1),np.minimum(z['support'],160));req(valid,z['strength']>0)
  assert not (np.diff(z['strength'],axis=1)>0).any()
 return z,dict(panel=s.name,source=root,signal=s.source,sha=sha(path),receipt=sha(note),fit=s.details['fit_sha'],model=str(z['fit_sha256']))
def rank(s,v,transfer=False,pad=False):
 for i in range(0,s.n,2048):
  part=v[i:i+2048]
  sc._top(part,len(part),AXIS,pad=pad)
  if transfer:assert not s.direct[part[part>=0]].any()
 return sc._pair_rank(v,s.q,s.t)
def slates(s):
 n=s.name;z,meta=signed_asset(s,'slates/'+n);ledger=[meta]
 top,fold=original(s)
 req(z['fold'],fold)
 req(z['preserve'][:,:10],top[FIX]);req(z['receiver'][:,:10],top['receiver'])
 assert z['ids'].shape==(s.n,160) and np.isfinite(z['slot']).all() and np.all(np.diff(z['slot'],axis=1)<=0)
 # Replay the committed 12 candidates, respecting the tie conventions of the original fit.
 k=0;files=jread(PUB/f'journal/seats_{n}.json')['files']
 for key,h in sorted(files.items()):
  key=key.replace('\\','/')
  if not key.endswith('.npz'):continue
  assert key.startswith(f'publication/results/seats/{n}/p')and '..'not in key
  f=BASE/key;assert sha(f)==h
  part=load(f,'ids')['ids'][:,12:]
  req(z['ids'][k:k+len(part),:12],part);k+=len(part)
 assert k==s.n
 slots=~s.direct[top[FIX]]
 values=dict(transfer=rank(s,z['ids'],True),preserve=rank(s,z['preserve']),receiver=rank(s,z['receiver']))
 for method in ('contact','sequence','order','random'):
  slug='indicators/'+n if method=='contact'else 'controls/'+n+'_'+method
  arr,card=signed_asset(s,slug);ledger.append(card)
  values[method]=rank(s,arr['top'],True,True)
  if method=='contact':
   req(arr['ids'],z['ids'])
   q=s.q;pos=values['transfer'];score=np.zeros(len(pos),bool);found=pos>0
   score[found]=arr['score'][q[found],pos[found]-1]>0
   values['base_with_signal']=score.astype('i4')
  del arr
 return values,slots,ledger

def paths(s):
 ledger=[];values={}
 if s.name in HELD:return values,ledger
 for prefix in PATHS:
  mark=prefix+'_wide_91783'
  jp=PUB/f'journal/{mark}_common.json';m=jread(jp)
  assert m['axis']==FULL and m['inputs']==s.details['fit_sha']and m['fit']=='common'
  assert m['names'][s.name]==s.source and m['config']['epochs']==44
  files={k.replace('\\','/'):h for k,h in m['files'].items()}
  parent=f'publication/results/paths/{s.name}/'
  for key,h in sorted(files.items()):
   if not key.startswith(parent+mark+'_')or not key.endswith('.npz'):continue
   p=BASE/key;assert p.parent==PUB/f'results/paths/{s.name}' and sha(p)==h
   d=load(p,'top','order','top_scores','method','source_sha','axis_sha256')
   assert str(d['source_sha'])==s.source and str(d['axis_sha256'])==FULL and str(d['method'])==p.stem
   assert d['top'].shape==(s.n,100) and np.isfinite(d['top_scores']).all()
   assert np.all(np.diff(d['top_scores'],axis=1)<=0)
   req(d['order'],d['top'][:,:10])
   method=p.stem.replace('_wide_91783','')
   assert method not in values
   values[method]=rank(s,d['top'])
   ledger.append(dict(panel=s.name,source=method,signal=s.source,sha=h,receipt=sha(jp),fit=m['inputs'],model=m['model_sha']))
 assert len(ledger)==15
 return values,ledger

def scopes(s,base):
 keep=masks(s)
 if s.name not in HELD:return {k:keep[k]for k in ('identity','exclude_grant','absent_and_novel')if k in keep}
 lab=keep['held_only']
 known=np.zeros(len(lab),bool)
 for cf in range(5):
  inside=s.fold[s.q]==cf;support=~inside&lab&base&(s.y==1)
  known[inside]=np.isin(s.t[inside],s.t[support])
 return dict(held=lab,both_banks=keep['both_banks_unseen'],no_prefix_positive=lab&~known,prior_prefix_positive=lab&known)
def first(k,x):return (x>0)&(x<=k)
def quickcheck(name):
 s=build(name);v,slot,log=slates(s);path,extra=paths(s)
 base=first(12,v['transfer']);wide=v['transfer']>0
 contact=v['contact']>0
 new=np.logical_or.reduce([x>0 for x in path.values()])if path else np.zeros(len(base),bool)
 for key,z in scopes(s,base).items():
  if key in ('both_banks','prior_prefix_positive'):continue
  brief=[]
  for ic in [base,wide,contact,wide|contact,new,wide|contact|new]:
   a=z&ic&(s.y==1);w=z&ic&(s.y==0)
   brief.append((count(a),count(w),len(np.unique(s.t[a]))))
  stamp(name,key,brief)
 return s,v,path,slot,log+extra

def opportunity_catalog(v,path):
 first12=first(12,v['transfer'])
 wide=v['transfer']>0;contacts=v['contact']>0;u=wide|contacts
 choices={};rated={}
 for src in ('transfer','preserve','receiver','contact','sequence','order','random'):
  for k in ((10,12,24,48,80,100,160)if src=='transfer'else (10,12,100,160)):
   key=src+str(k);choices[key]=first(k,v[src]);rated[key]=v[src]
 choices['base160_contact_signal']=v['base_with_signal']>0
 for mode in ('contact','sequence','order','random'):
  choices['wide_plus_'+mode]=wide|(v[mode]>0)
 picks=v['sequence']>0
 choices['wide_plus_sequence_contact']=u|picks
 choices['wide_plus_80_80']=wide|first(80,v['sequence'])|first(80,v['contact'])
 choices['half_sequence']=first(80,v['transfer'])|first(80,v['sequence'])
 choices['half_contact']=first(80,v['transfer'])|first(80,v['contact'])
 choices['wide_sequence_random']=wide|picks|(v['random']>0)
 choices['wide_sequence_order']=wide|picks|(v['order']>0)
 assert np.all(first12<=wide)
 if not path:return choices,rated
 for src,ranked in path.items():
  for k in (10,100):
   key=src+'_'+str(k);choices[key]=first(k,ranked);rated[key]=ranked
  choices['wide_contact_plus_'+src]=u|(ranked>0)
 def union(allow):
  return np.logical_or.reduce([r>0 for method,r in path.items()if allow(method)])
 for family in PATHS:
  keep=union(lambda k:k.startswith(family+'_'))
  choices['all_'+family]=keep
  choices['wide_contact_plus_all_'+family]=u|keep
 active=union(lambda k:not k.startswith('aligned_all_random_'))
 every=union(lambda k:True)
 choices.update(paths_all=every,paths_substantive=active,all_sources=u|every,substantive_union=u|active,wide_paths=wide|active)
 choices['supplement_sequence']=u|active|picks
 choices['supplement_sequence_no_contact']=wide|active|picks
 for family in PATHS:
  if family=='aligned_all_random':continue
  without=union(lambda k:not k.startswith(('aligned_all_random_',family+'_')))
  choices['without_'+family]=u|without
 return choices,rated

def metrics(s,key,hit,terms,sl,method,compared,ranked=None):
 q,t,y=terms
 act=y==1;weak=~act;good=act&hit;bad=weak&hit
 pa=level(AXIS,t[act]);pw=level(AXIS,t[weak])
 ha=level(AXIS,t[good]);hw=level(AXIS,t[bad]);num=level(s.n,q[act]);pos=num>0
 sizes=level(s.n,q[good]);seen=pa>0
 # Oracle only. Direct slots remain occupied. The j-th available position
 # earns j/rank, so count earlier positives, then normalize by all actives.
 possible=sl[pos];budget=sizes[pos,None]
 ordinal=possible.cumsum(1)
 fit=possible&(ordinal<=budget)
 oracle=(fit*ordinal/np.arange(1,11)).sum(1)/num[pos]
 free=np.minimum(10,sizes[pos])/num[pos]
 assert np.all(oracle<=free+1e-12)and np.all(free<=1)
 n=count(good);m=count(bad);h=int(ha.argmax())
 axis=assets()[1]['acc']
 data=dict(panel=s.name,scope=key,method=method,active=count(act),weak=count(weak),
  proteins=count(pa),weak_proteins=count(pw),positive_queries=count(pos),
  A=n,W=m,A_proteins=count(ha),W_proteins=count(hw),A_queries=count(sizes),
  A_fraction=safe(n,count(act)),W_fraction=safe(m,count(weak)),
  macro_A=np.mean(ha[seen]/pa[seen]),top_acc=str(axis[h])if n else '',top_count=int(ha[h]),
  top_share=safe(ha[h],n),A_omit_max=n-int(ha[h]),effective_targets=safe(n*n,(ha*ha).sum()),
  zero_A_proteins=count(seen&(ha==0)),zero_A_queries=count(pos&(sizes==0)),
  fixed_oracle_A=count(fit),fixed_oracle_MAP=np.mean(oracle),free_oracle_MAP=np.mean(free))
 for ref,other in compared.items():
  r=other&act;rw=other&weak
  proteins=level(AXIS,t[r])>0
  new=level(AXIS,t[act&hit&~other])
  data.update({k+'_'+ref:v for k,v in dict(
    add_A=count(good&~other),lose_A=count(r&~hit),dA=n-count(r),add_W=count(bad&~other),lose_W=count(rw&~hit),dW=m-count(rw),
    add_proteins=count((ha>0)&~proteins),lose_proteins=count((ha==0)&proteins),
    d_proteins=count(ha)-count(proteins),add_top=str(axis[new.argmax()])if new.max()>0 else '',
    add_top_count=int(new.max()),add_A_omit_max=int(new.sum()-new.max())).items()})
 if ranked is not None and (method.endswith('_10')or method in {'transfer10','preserve10','receiver10','contact10','sequence10','order10','random10'}):
  actual=sc._query_metrics(s.n,q,y,ranked)
  data['observed_MAP10']=float(np.nanmean(actual['map10_all']))
  assert data['observed_MAP10']<=data['free_oracle_MAP']+1e-10
  if method=='preserve10':assert data['observed_MAP10']<=data['fixed_oracle_MAP']+1e-10
 return data

def assay_breakdown(s,mask,candidates,scope):
 q=s.q[mask];t=s.t[mask];y=s.y[mask];active=y==1
 meta=assets()[1]['acc']
 keep=mask[s.report_pair]
 qorig=np.flatnonzero(mask);rp=np.searchsorted(qorig,s.report_pair[keep]);doc=s.study[keep]
 _,inverse=np.unique(doc,return_inverse=True)
 n=level(AXIS,t)
 items={}
 for receipt in ('transfer12','transfer160','contact160','sequence160','order160','random160','wide_plus_contact',
                 'all_p_complete','all_chemistry_site_role','all_aligned_all_sites','all_aligned_all_random','substantive_union','all_sources',
                 'wide_plus_sequence','wide_plus_sequence_contact','supplement_sequence'):
  if receipt not in candidates:continue
  hit=candidates[receipt][mask];seen=hit&active
  items[receipt+'_A']=level(AXIS,t[seen]);items[receipt+'_W']=level(AXIS,t[hit&~active])
  src=seen[rp]
  pair=np.unique(np.column_stack((t[rp[src]],inverse.ravel()[src])),axis=0)
  items[receipt+'_studies']=level(AXIS,pair[:,0])
 records=[]
 for j in np.flatnonzero(n):
  values=t==j;docs=np.unique(doc[values[rp]])
  obj=dict(panel=s.name,scope=scope,acc=str(meta[j]),A=count(values&active),W=count(values&~active),
      papers=len(docs),sole_paper=str(docs[0])if len(docs)==1 else '',
      scaffolds=len(np.unique(s.scaffold[q[values]])))
  obj.update({k:int(v[j])for k,v in items.items()});records.append(obj)
 return records

def run(name):
 s,v,path,slots,ledger=quickcheck(name)
 choices,rated=opportunity_catalog(v,path)
 masks0=scopes(s,choices['transfer12'])
 allrows=[];targets=[];delta=[]
 for key,mask in masks0.items():
  assert mask.any() and not s.direct[s.t[mask]].any()
  terms=s.q[mask],s.t[mask],s.y[mask]
  compared={ref:choices[which][mask]for ref,which in [('vs12','transfer12'),('vs160','transfer160'),('vs_union','wide_plus_contact')]}
  for method,available in choices.items():
   row=metrics(s,key,available[mask],terms,slots,method,compared,rated[method][mask]if method in rated else None)
   allrows.append(row)
  targets.extend(assay_breakdown(s,mask,choices,key))
  pairs=[('wide_plus_contact','wide_plus_sequence'),('wide_plus_contact','wide_plus_random'),('wide_plus_contact','wide_plus_order')]
  pairs+=[('wide_plus_sequence_contact','wide_plus_sequence'),('wide_plus_sequence_contact','wide_sequence_order'),
    ('wide_plus_sequence_contact','wide_sequence_random'),('wide_plus_80_80','wide_plus_sequence'),('half_sequence','transfer160'),('half_contact','transfer160')]
  if path:
   pairs+=[('supplement_sequence','substantive_union'),('supplement_sequence','supplement_sequence_no_contact')]
   pairs+=[('substantive_union','wide_plus_contact'),('all_sources','substantive_union')]
   for head in ['mixed','robust','residual']:
    for k in (10,100):
     pairs.append((f'aligned_all_sites_{head}_{k}',f'aligned_all_random_{head}_{k}'))
  q,t,y=terms
  cohort=clusters(s,mask)
  for left,right in pairs:
   a=choices[left][mask];b=choices[right][mask];entry=dict(panel=s.name,scope=key,method=left,control=right)
   for tag,valid in [('A',y==1),('W',y==0)]:
    change=a[valid].astype(float)-b[valid]
    h=cohort[q[valid]]
    low,high=sc._cluster_boot(change[:,None],h,2400,17944)[:,0]
    target_delta=level(AXIS,t[valid],change)
    entry.update({tag+'_'+k:v for k,v in dict(n=count(valid),units=len(np.unique(h)),d=int(change.sum()),delta=float(change.mean()),
        lo=low,hi=high,better=count(target_delta>0),worse=count(target_delta<0),gain_top=int(target_delta.max()),
        top=str(assets()[1]['acc'][target_delta.argmax()])if target_delta.max()>0 else '',
        d_omit_lead=int(change.sum()-target_delta.max())).items()})
   delta.append(entry)
 return allrows,targets,ledger,delta

COMPACT=('preserve10','transfer12','transfer24','transfer48','transfer80','transfer160','contact160','wide_plus_contact','wide_plus_sequence',
 'wide_plus_order','wide_plus_random','all_p_complete','all_aligned_all_sites','all_aligned_all_random','all_chemistry_site_role',
 'wide_contact_plus_all_chemistry_site_role','paths_substantive','substantive_union','all_sources','supplement_sequence',
 'wide_plus_sequence_contact','wide_plus_80_80','half_sequence','half_contact')
def main():
 tables={'scores':[],'proteins':[],'sources':[],'controls':[]}
 for name in DEVELOPMENT:
  for folder,part in zip(tables,run(name)):tables[folder].extend(part)
  gc.collect()
 RECORD.mkdir(exist_ok=True,parents=True)
 for k,v in tables.items():sc._save(RECORD/(k+'.tsv'),v)
 assert len(tables['sources'])==70
 compact=[r for r in tables['scores']if r['method']in COMPACT]
 focus=[r for r in tables['proteins']if r['panel']not in HELD and r['A']>0]
 sc._save(H/'opportunity_summary.tsv',compact)
 sc._save(H/'opportunity_external.tsv',focus)
 sc._save(H/'opportunity_controls.tsv',tables['controls'])
 out={k:sha(RECORD/(k+'.tsv'))for k in tables}
 summary={k:sha(H/f'opportunity_{k}.tsv')for k in ['summary','external','controls']}
 logjson(H/'opportunity_sources.json',dict(code=sha(Path(__file__)),axis=FULL,guard=GATE_SHA,
  signed=tables['sources'],private=out,compact=summary,bootstrap=2400,
  note='Fixed challenge and transfer-role nomination opportunities. Positive count does not establish rank quality or enrichment.'))
 stamp('complete',len(tables['scores']),'opportunities',len(focus),'external protein records')
if __name__=='__main__':main()
