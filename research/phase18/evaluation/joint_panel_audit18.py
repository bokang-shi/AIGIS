"""Seal full competitive orders, then quantify measured development effects.

All inputs to the first step are historical or unlabelled. The downstream
scorer opens only the approved, compact, anonymised development packet.
"""
from joint_panel_apply18 import *
from joint_panel_policy18 import allocate,ALTERNATIVES
from joint_novel_apply18 import MODEL
from joint_broad_service18 import rerank,FIELDS
import csv,hashlib
PACKET='f649b70663e21b3ca22e63a35a5327f17b5c471d1d94a682770f65cf4e47f54a'
CODES=('joint_panel_audit18.py','joint_panel_policy18.py','test_joint_panel18.py','joint_broad_service18.py')
PRINCIPAL=('series','review','priority','head_safe','series_protected','mixed_direct','recover','equilibrate','expand')
def folder(local):
 root=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25' if local else Path(os.environ['RUN'])/'workstation'
 return root/'evaluation/broad_joint'
def ledger(local=False):
 base=folder(local)/'scorecard'
 assert sha(base/'packet.json')==PACKET
 meta=jsonread(base/'packet.json')
 assert meta['axis']==AXIS and meta['guard']==GUARD and meta['source']==sha(SPEC)==SIG
 assert meta['fields']==list(FIELDS)
 return meta,base
def frame(mode,local=False,full=True):
 meta,base=ledger(local)
 independent=base/'independent.npz'
 assert sha(independent)==meta['files']['independent']
 own=read(independent);x=own['orient'].astype('i4');known=own['known']
 assert x.shape==(47751,6,10)and known.shape==(20429,)and int(known.sum())==1593
 a=load_direct(local);p,s,proof=graph(a,mode)
 assert sha(inputs(local)['registration'])==meta['source_guard']
 assert known[a.ids].all()
 split=mode.split('_')[0]
 choose=np.arange(len(p),dtype='i4')
 if split=='forward':choose=choose[a.novel]
 f=base.parent/'forecasts'/(split+'.json');prior=jsonread(f)
 assert sha(f)==meta['screen']['predictions'][split]and prior['contract']==meta['screen']['schedule']
 assert sha(f.with_suffix('.npz'))==prior['data']
 objects=('sure_dual_agree','early_dual','sure_dual_order','early_dual_order')
 saved=read(f.with_suffix('.npz'),*objects)
 live={k:v[choose].astype('i4')for k,v in saved.items()}
 if '_'in mode:
  for prefix,tag,strategy in [('sure','broad_sure','dual_agree'),('early','aligned_minimal_first','dual')]:
   variants=(strategy,'dual_order')
   y,_=rerank(x[choose],x,p[choose],s[choose],known,baseline=tag,strategies=variants,batch=256)
   for key,array in y.items():live[prefix+'_'+key]=array
 else:
  # Confirm paired eligibility and a random subset of the archived anchors.
  test=np.random.default_rng(75431).choice(choose,68,replace=False)
  for prefix,tag,strategy in [('sure','broad_sure','dual_agree'),('early','aligned_minimal_first','dual')]:
   y,_=rerank(x[test],x,p[test],s[test],known,baseline=tag,strategies=(strategy,'dual_order'),batch=26)
   for key,array in y.items():np.testing.assert_array_equal(array,saved[prefix+'_'+key][test])
 live['sure']=x[choose,0];live['early']=x[choose,1]
 return choose,known,p,s,proof,live
def product(mode,directory0,condition,ids,peers,assignment):
 d=directory0/condition
 js=d/(mode+'.json');data=js.with_suffix('.npz')
 v=jsonread(js)
 assert v['mode']==mode and v['source']==SIG and v['graph']==stamp(peers)and v['assignment']==assignment
 assert v['data']==sha(data)and v['rows']==len(ids)and v['order']==stamp(ids)
 for k,h in v['code'].items():assert sha(HERE/k)==h,k
 if condition=='first_study':assert v['models']==MODEL
 else:assert model_card(directory0)[0]==v['models']
 z=read(data);assert set(z)==set(v['fields'])
 for k,h in v['fields'].items():assert stamp(z[k])==h,k
 np.testing.assert_array_equal(z.pop('index'),ids)
 return z,sha(js)
def seal(mode):
 root=directory()
 ids,known,p,s,assignment,orders=frame(mode)
 d,digest1=product(mode,root,'direct',ids,p,assignment)
 u,digest2=product(mode,root,'first_study',ids,p,assignment)
 for bank,h in [(d,True),(u,False)]:
  for key,value in bank.items():
   if key.endswith('_gate'):
    assert np.isfinite(value).all();continue
   assert value.shape==(len(ids),12)and(value>=0).all()and(value<len(known)).all()
   assert np.all(known[value]==h)and(np.diff(np.sort(value,axis=1))>0).all()
 signature=dict(conditions=mode,packet=PACKET,code={k:sha(HERE/k)for k in CODES},
   source=SIG,solution=MODEL,inputs=dict(direct=digest1,first_study=digest2),rows=len(ids))
 path=root/'decisions'/(mode+'.npz');note=path.with_suffix('.json')
 if note.exists():
  card=jsonread(note);assert card['signature']==signature and card['data']==sha(path)
  return note
 sure=orders['sure_dual_agree'];early=orders['early_dual']
 final=allocate(sure,early,known,d,u,p[ids],s[ids])
 for test in (np.r_[0,1,1,7,len(ids)-1],np.random.default_rng(19431).choice(len(ids),291,replace=False)):
  checks=allocate(sure[test],early[test],known,{k:v[test]for k,v in d.items()},{k:v[test]for k,v in u.items()},
     p[ids[test]],s[ids[test]],batch=37)
  for k,value in final.items():np.testing.assert_array_equal(value[test],checks[k])
 orders={k:v.astype('i2')for k,v in {**orders,**final}.items()}
 # Shortlists remain diagnostic, separate from actual 20,429-way outputs.
 offers={'proposed_'+key:v[:,:10]for key,v in u.items()if not key.endswith('_gate')}
 offers.update({'offered_'+key:v[:,:10]for key,v in d.items()if not key.endswith('_gate')})
 exposed=np.column_stack([d['joint_gate'],u['transport_gate'],u['distinct_gate']])
 write(path,**orders,**offers,ids=ids,evidence=exposed)
 card=dict(job=os.environ['PBS_JOBID'],signature=signature,data=sha(path),public=list(orders),
      diagnostic=list(offers),hashes={k:stamp(v)for k,v in orders.items()})
 write(note,card)
 print('ranking seal',mode,len(orders),sha(note),flush=True)
 return note
def labels(local=False):
 meta,base=ledger(local);path=base/'evaluation.npz'
 assert sha(path)==meta['files']['evaluation']
 return meta,read(path)
def pack_panel(name,scope,meta,arrays,index):
 def val(key):return arrays[name+'_'+key]
 k=val('scope_'+scope);source=meta['roles'][name][scope]
 raw=val('q')[k];t=val('t')[k].astype('i4');y=val('y')[k].astype('i1')
 origin=np.full(47751,-1,'i4');origin[index]=np.arange(len(index))
 ix=origin[raw];assert (ix>=0).all()and len(ix)==source['pairs']
 eligible,q=np.unique(ix,return_inverse=True);q=q.ravel()
 assert len(eligible)==source['queries']and int(y.sum())==source['active']
 assert len(np.unique(q.astype('i8')*20429+t))==len(q)and set(y)=={0,1}
 remap=np.full(len(k),-1,'i4');remap[k]=np.arange(k.sum())
 links=remap[val('event')];ok=links>=0
 pair=links[ok];paper=val('paper')[ok]
 pi=paper.astype('i8')*len(eligible)+q[pair]
 units,inverse=np.unique(pi,return_inverse=True)
 active=np.bincount(inverse.ravel(),weights=y[pair])>0
 doc,z=np.unique(units[active]//len(eligible),return_inverse=True)
 study=dict(row=inverse.ravel(),pair=pair,valid=active,group=z.ravel(),reports=len(doc))
 unique,target=np.unique(t[y==1],return_counts=True)
 valid=np.flatnonzero(np.bincount(q[y==1],minlength=len(eligible)))
 assert len(unique)==source['proteins']and len(valid)==source['positive']
 cl=np.zeros(len(eligible),'i4');cl[q]=val('component_'+scope)[k]
 assert np.array_equal(cl[q],val('component_'+scope)[k])
 return SimpleNamespace(rows=source,name=name,scope=scope,q=q,ix=ix,t=t,y=y,eligible=eligible,valid=valid,
    group=cl[valid],report=study,papers=len(doc),active_targets=unique,totals=target,acc=arrays['acc'])
def credit(n,q,y,rank):
 positive=(y==1);ok=rank>0
 high=positive&ok
 active=np.bincount(q[positive],minlength=n)
 mat=np.zeros((n,10),'u1')
 mat[q[high],rank[high]-1]=1
 assert mat.sum()==high.sum()
 a=np.cumsum(mat,axis=1);value=np.zeros(len(y),'f8')
 value[high]=a[q[high],rank[high]-1]/rank[high]/active[q[high]]
 ap=np.bincount(q,weights=value,minlength=n)
 return value,ap,mat
def accuracy(d,order):
 hits=order[d.ix]==d.t[:,None]
 rank=np.where(hits.any(1),hits.argmax(1)+1,0)
 valid=d.valid
 pair,ap,mat=credit(len(d.eligible),d.q,d.y,rank)
 assert len(valid)>0
 by_query=np.bincount(d.q[d.y==1],minlength=len(d.eligible))
 info=d.report
 _,pooled,_=credit(len(info['valid']),info['row'],d.y[info['pair']],rank[info['pair']])
 reports=np.bincount(info['group'],weights=pooled[info['valid']])/np.bincount(info['group'])
 A=(rank>0)&(d.y==1);W=(rank>0)&(d.y==0)
 protein=np.bincount(d.t,weights=pair,minlength=20429)
 macro=(protein[d.active_targets]/d.totals).mean()
 summary=dict(map10=float(ap[valid].mean()),study=float(reports.mean()),macro=float(macro),
   A=int(A.sum()),W=int(W.sum()),A1=int((A&(rank==1)).sum()),W1=int((W&(rank==1)).sum()),
   targets=len(np.unique(d.t[A])),first=float(mat[valid,0].mean()),recall=float((mat.sum(1)[valid]/by_query[valid]).mean()))
 return SimpleNamespace(measures=summary,rank=rank,ap=ap[valid],study=reports,protein=protein,A=A,W=W,pair=pair)
def intervals(codes,z):
 group,i=np.unique(codes,return_inverse=True);i=i.ravel()
 w=np.bincount(i)
 totals=np.column_stack([np.bincount(i,weights=np.asarray(x,'f8'))for x in z])
 rng=np.random.default_rng(317011)
 samples=[]
 for j in range(0,2400,96):
  b=rng.standard_exponential((min(96,2400-j),len(group)))
  samples.append((b@totals)/(b@w)[:,None])
 lower,upper=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
 return lower,upper,len(group)
def measured(d,orders,public,mode):
 common=dict(mode=mode,panel=d.name,scope=d.scope,**d.rows,studies=d.papers)
 score=[];contrast=[];detail=[]
 use={k:v for k,v in orders.items()if k in public or k.startswith('proposed_'if d.name=='offaxis'else'offered_')}
 cache={k:accuracy(d,v)for k,v in use.items()}
 for k,x in cache.items():
  score.append(dict(**common,method=k,competition='full'if k in public else'role_only',**x.measures))
 tests=[(k,base)for k in PRINCIPAL for base in ('early_dual','sure_dual_agree')]
 tests.extend([('series','rank_gain'),('series','series_control'),('series','series_isolated'),
    ('review','mixed_direct'),('priority','wide_review'),('recover','rank_gain'),('series','historical')])
 a=[cache[k].ap-cache[b].ap for k,b in tests];lo,hi,n=intervals(d.group,a)
 for j,(k,b)in enumerate(tests):
  x=cache[k];p=cache[b];u=x.measures;v=p.measures
  by=x.protein-p.protein
  leader=np.argmax(np.abs(by))
  keep=~np.isin(d.valid,d.q[d.t==leader])
  delta=a[j]
  contrast.append(dict(**common,method=k,reference=b,map10=u['map10'],base=v['map10'],
   delta=delta.mean(),lo=lo[j],hi=hi[j],groups=n,up=int((delta>0).sum()),down=int((delta<0).sum()),
   study_delta=u['study']-v['study'],macro_delta=u['macro']-v['macro'],dA=u['A']-v['A'],dW=u['W']-v['W'],
   gain_A=int((x.A&~p.A).sum()),loss_A=int((p.A&~x.A).sum()),gain_W=int((x.W&~p.W).sum()),loss_W=int((p.W&~x.W).sum()),
   target_delta=u['targets']-v['targets'],influence=str(d.acc[leader])if np.abs(by).max()>0 else'none',
   influence_delta=by[leader]/len(delta),remove_queries=float(delta[keep].mean())if keep.any()else''))
 if d.scope in ('identity','new_scaffold'):
  selected=(*PRINCIPAL,'early_dual','sure_dual_agree','rank_gain','series_control')
  for k in selected:
   u=cache[k];found=np.bincount(d.t[u.A],minlength=20429);weak=np.bincount(d.t[u.W],minlength=20429)
   weak_all=np.bincount(d.t[d.y==0],minlength=20429)
   for t,count in zip(d.active_targets,d.totals,strict=True):
    detail.append(dict(mode=mode,panel=d.name,scope=d.scope,method=k,protein=str(d.acc[t]),active=count,
      weak=weak_all[t],A=found[t],W=weak[t],map_credit=u.protein[t]/len(u.ap)))
 return score,contrast,detail
def export(f,values):
 with f.open('w',encoding='utf8',newline='')as g:
  w=csv.DictWriter(g,fieldnames=list(values[0].keys()),delimiter='\t',lineterminator='\n')
  w.writeheader();w.writerows(values)
 return sha(f)
def score(mode,note,local=False):
 path=note.with_suffix('.npz')
 signed=jsonread(note);assert signed['signature']['packet']==PACKET and signed['data']==sha(path)
 for k,h in signed['signature']['code'].items():assert sha(HERE/k)==h
 raw=read(path)
 ids=raw.pop('ids');raw.pop('evidence')
 assert len(ids)==signed['signature']['rows']and set(raw)==set(signed['public'])|set(signed['diagnostic'])
 for k,h in signed['hashes'].items():assert stamp(raw[k])==h
 metadata,y=labels(local)
 scores=[];tests=[];items=[]
 for panel,groups in metadata['roles'].items():
  for key in groups:
   if key.startswith(('new_scaffold','strict_excluded'))!=mode.startswith('forward'):continue
   d=pack_panel(panel,key,metadata,y,ids)
   m,t,p=measured(d,raw,signed['public'],mode);scores+=m;tests+=t;items+=p
   print('scored',panel,key,len(m),flush=True)
 dest=directory()/'report'/mode;dest.mkdir(exist_ok=True,parents=True)
 outputs={k:export(dest/(k+'.tsv'),v)for k,v in [('summary',scores),('effects',tests),('receptors',items)]}
 record=dict(code=sha(Path(__file__)),assay=metadata['files']['evaluation'],packet=PACKET,orders=sha(note),
   stage='development only, full scores distinct from role-only diagnostics',signatures=signed['signature'],
   counts=[len(scores),len(tests),len(items)],job=os.environ['PBS_JOBID'],output=outputs)
 write(dest/'checks.json',record)
 print('verified',mode,record['counts'],sha(dest/'checks.json'),flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,required=True,choices=range(1,len(CONDITIONS)+1))
 p.add_argument('--only-seal',action='store_true')
 args=p.parse_args()
 mode=CONDITIONS[args.slot-1]
 note=seal(mode)
 if not args.only_seal:score(mode,note)
