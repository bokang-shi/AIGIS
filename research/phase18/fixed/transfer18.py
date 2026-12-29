"""Uniform-axis learned admission with strictly nested donor fitting.

Usage: python transfer18.py [prot0|family1|offaxis] [--smoke]
offaxis and offaxis_c34_clean share a learner only after identity of all training
arrays is verified. Saved scores and top ranks use the common pred18 schema.
"""
from competition18 import *
import admit
PANELS=('prot0','family1','offaxis')
METHODS=('direct','ballot',*VARS,'raw_retrieval','combined','admission','selective','zero_support','retention','discovery')
K=112
def inference_source(name,p,models,trees):
 scripts=['admit.py','episodes18.py','slate18.py','competition18.py','transfer18.py']
 path=HERE.parent/'engine'
 return {'training':bank_id(p),'panel':name,'holdout':groupcheck(p),
  'models':{k:sha(v)for k,v in {**models,**trees}.items()},
  'code':code_id([HERE/k for k in scripts]+[path/k for k in ['paths18.py','panel18.py','pred18.py','route18.py']]),
  'axis':str(axis()['axis_sha256']),'methods':list(METHODS),'k':K}
def small_panel(p):
 fixture=mini(training(p));ix=p['ix'][:5];sel=p['q']<len(ix)
 sub={k:p[k][sel]for k in ('q','t','y')};sub['ix']=ix
 if 'packed'in p:sub['packed']=p['packed'][:len(ix)]
 return {**p,**fixture,**sub}
def bundle(model_paths,tree_paths,device):
 nets={};header=None
 for tag,path in model_paths.items():
  net,names=load_net(path,device)
  if header is None:header=names
  assert header==names
  nets[tag]=net
 trees={k:lgb.Booster(model_file=str(v))for k,v in tree_paths.items()}
 for t in trees.values():assert t.feature_name()==header
 assert tuple(nets)==VARS
 return nets,trees,header
def judgment(z):
 a,b,c,v,w,q,h=z.unbind(-1)
 return .70*a+.23*w+.07*h
def assess(x,ballot,direct,nets,trees,known):
 n,p=len(x),x.shape[1];dev=x.device
 # The full neural slate is scored before any truncation or conditioned intervention.
 votes={'direct':direct,'ballot':ballot}
 for col,name in enumerate(VARS):
  raw=nets[name](x)
  votes[name]=judgment(raw)
  if name=='full':full=raw
  if name=='fusion':fusion=raw
 mixed=.58*full+.42*fusion
 a,b,c,v,w,q,h=mixed.unbind(-1)
 votes['raw_retrieval']=a
 main=.76*judgment(mixed)+.12*votes['coverage_free']+.12*votes['early']
 votes['combined']=main
 votes['selective']=main+.36*nnf.logsigmoid(b).clamp(min=-6.)-.12*nnf.softplus(v)
 mask=known[None,:]
 def norm(x):
  return torch.logsumexp(x.masked_fill(mask,-1e5),1,keepdim=True)
 # Redistribute evidence within zero-support recipients, preserving aggregate exponential mass.
 cold=.5*main+.5*q
 cold=cold-norm(cold)+norm(main)
 fused=torch.where(mask,main,cold)
 votes['zero_support']=fused
 # These predeclared shifts describe a retrospective discovery-retention trade-off.
 # x_known means training support only. No true held label or membership enters.
 votes['retention']=fused+mask.float()*1.6
 votes['discovery']=fused-mask.float()*1.6
 # A tree can alter admission only for its own naturally qualified proposal set.
 short=ballot.topk(HARD,dim=1).indices
 data=x[torch.arange(n,device=dev)[:,None],short].reshape(-1,x.shape[-1]).float().cpu().numpy()
 vals={tag:tensor(model.predict(data,raw_score=True,num_threads=TH).reshape(n,HARD).astype('f'),dev)for tag,model in trees.items()}
 tree=vals['recover']+.3*nnf.logsigmoid(vals['choice'])
 inside=fused.gather(1,short)
 anchor=torch.logsumexp(inside,1,keepdim=True)
 tree=tree-torch.logsumexp(tree,1,keepdim=True)+anchor
 delta=(tree-inside).clamp(-3.,3.)
 votes['admission']=fused.scatter_add(1,short,.38*delta)
 assert set(votes)==set(METHODS)
 return votes
def blockpath(folder,start):return folder/f'b{start:06d}.npz'
def block_arrays(p,start,end,cols,save_block=None):
 i,j=np.searchsorted(p['q'],[start,end])
 for name,c in cols.items():
  for key in ('top','raw','held','test_scores'):
   arr=getattr(c,key);sl=slice(i,j)if key=='test_scores'else slice(start,end)
   tag=name+'__'+key
   if save_block is None:yield tag,arr[sl]
   else:arr[sl]=save_block[tag]
  if save_block is not None:c.written[start:end]=True
def sample_record(bank,tops,x,features,votes,q,scorer):
 # Logical handoff: null legacy index is valid only with protein-conditioned evidence.
 z=axis();a_id=str(z['axis_sha256']);d=bank.d;rows=[]
 by={int(k):j for j,k in enumerate(d)}
 x_cpu=x[0].float().cpu().numpy()
 ids=tops[0].tolist()
 # Include example recipients without ligand labels even if not selected.
 unseen=np.flatnonzero(z['t']<0)
 ids=list(dict.fromkeys(ids+[int(unseen[0]),int(unseen[-1])]))
 for index in ids:
  old=int(z['t'][index]);where=by.get(index)
  def channel(k):return float(x_cpu[index,features.index(k)])
  values={k:float(u[0,index])for k,u in votes.items()};values['protein_conditioned']=values['admission']
  direct=(0.,0.)if where is None else (float(bank.r['pos0'][q,where]),float(bank.r['neg0'][q,where]))
  evidence=(channel('p_multiview_sum_active'),channel('p_multiview_sum_weak'))
  c=(0,0)if where is None else tuple(int(bank.counts[k][where])for k in ('active_ligands','weak_ligands'))
  donor_axis=hasharrays(d)
  rows.append(admit.record(str(q),str(z['acc'][index]),a_id,old if old>=0 else None,scorer,values,
   direct=direct,donor=evidence,support=(*c,None),sequence='sha256:'+str(z['seq_sha256'][index]),
   embedding='esm-full:'+str(z['acc'][index]),donor_axis=donor_axis,
   links=dict(domain='interpro:'+str(z['acc'][index]),transfer='multiview:'+str(z['acc'][index]))))
 return rows
def supported_pairs(p):
 """Secondary retrospective diagnostic, called only after all primary orders are sealed.

 Uses the same excluded query compounds, restricted to donors with historical support.
 A retained target is allowed prior labels from different compounds and documents.
 """
 assert p['name']in ('prot0','family1')
 s=read(B/'study.npz','t','lig','i','doc','y')
 z=axis();tt=z['legacy_to_row'][s['t']]
 native=np.isin(tt,np.unique(p['target']))
 other=~np.isin(z['seq_group'][tt],z['seq_group'][p['hold']])
 use=np.isin(s['i'],p['ix'])&native&other&~np.isin(s['doc'],p['trdoc'])
 assert not np.intersect1d(s['doc'][use],p['trdoc']).size
 assert not np.intersect1d(s['i'][use],p['lig']).size
 assert not np.intersect1d(s['lig'][use],s['lig'][p['tr']]).size
 assert not np.intersect1d(tt[use],p['hold']).size
 assert not np.intersect1d(z['seq_group'][tt[use]],z['seq_group'][p['hold']]).size
 assert not use[p['tr']].any()and np.all(tt[use]>=0)
 q=np.searchsorted(p['ix'],s['i'][use]);assert np.array_equal(p['ix'][q],s['i'][use])
 q,t,y,c=unique_pairs(q,tt[use],s['y'][use],p['n'])
 u={**p,'q':q,'t':t,'y':y,'conflicts':c,'doc':s['doc'][use]}
 return u
def supported_eval(p,cols):
 z=supported_pairs(p)
 base=metrics(z,cols['direct'].top);both=metrics(p,cols['direct'].top)
 res=[]
 for k,c in cols.items():
  a=metrics(z,c.top);b=metrics(p,c.top)
  res.append(dict(panel=p['name'],method=c.method,queries=np.unique(z['q']).size,
   measured=len(z['y']),positive=int(z['y'].sum()),weak=int((z['y']==0).sum()),excluded_conflicts=z['conflicts'],
   targets=np.unique(z['t']).size,studies=np.unique(z['doc']).size,
   held_map10=b['map10'],held_active=b['hits10'],held_gain_vs_direct=b['hits10']-both['hits10'],
   supported_map10=a['map10'],supported_active=a['hits10'],supported_weak=a['weak10'],
   supported_gain_vs_direct=a['hits10']-base['hits10'],supported_weak_vs_direct=a['weak10']-base['weak10']))
 return res
@torch.inference_mode()
def predict(p,model_paths,tree_paths,device,tiny=False):
 start=time.time();name=p['name'];outname=name+('_smoke'if tiny else '')
 if tiny:p=small_panel(p)
 prefix='smoke_'if tiny else 'admit18_'
 out=RESULT/outname;folder=CACHE/outname/'prediction'
 identity=inference_source(name,p,model_paths,tree_paths)
 outspec=REPORT/(outname+'_complete.json')
 if outspec.is_file():
  spec=load(outspec);saved=[out/(prefix+tag+'.npz')for tag in METHODS]
  if spec['identity']==identity and all(k.is_file()and sha(k)==spec['files'].get(k.name)for k in saved):
   stamp(outname,'all verified');return
 j,s=final_nn(p,device)
 identity_block={**identity,'ligand_search':hasharrays(j,s)}
 stamp(outname,'outer query count',len(j))
 bank=FeatureBank(training(p),j,s,device)
 nets,trees,header=bundle(model_paths,tree_paths,device)
 n=len(p['ix']);cols={tag:Collector(p,prefix+tag,k=K)for tag in METHODS}
 isknown=bank.static['x_known']>0
 assert int(isknown.sum())==len(bank.d)
 free=torch.cuda.mem_get_info()[0]if device=='cuda'else 0
 block=(80 if free>29.e9 else 48)if device=='cuda'else 3
 key=bank.tie.double()*1.e-11
 records=out/'candidate_v1_examples.json';support=out/'reference.npz';trace=[]
 save(support,donor=bank.d,nearest=bank.aux['sim0'],direct_hits=bank.aux['positive_donors'],source_sha=groupcheck(p))
 for first in range(0,n,4096):
  last=min(n,first+4096);path=blockpath(folder,first)
  attrs={**identity_block,'start':first,'end':last}
  if check(path,attrs)and records.exists():
   z=read(path);list(block_arrays(p,first,last,cols,z));del z
   stamp(outname,first,'verified block');continue
  t0=time.time()
  for a in range(first,last,block):
   b=min(a+block,last);x,names,v,raw=bank.batch(a,b)
   assert list(names)==header
   votes=assess(x,v,raw,nets,trees,isknown)
   for tag,values in votes.items():cols[tag].add(a,values.double()+key)
   if a==0:write(records,sample_record(bank,cols['admission'].top[:1,:12],x,names,votes,a,prefix+'nested'))
   del x,v,raw,votes
  ab=dict(block_arrays(p,first,last,cols))
  assert all(np.isfinite(a).all()for a in ab.values())
  save(path,**ab);receipt(path,attrs)
  elapsed=time.time()-t0
  info=dict(start=first,end=last,seconds=round(elapsed,2),qps=round((last-first)/elapsed,3),gpu_bytes=int(torch.cuda.max_memory_allocated())if device=='cuda'else 0)
  trace.append(info);stamp(outname,'scored',info)
 report=REPORT/(outname+'.tsv');files=[records,support,report];rows=[]
 for tag,c in cols.items():
  path,row=c.finish(out,details=not tiny)
  files.append(path)
  row['zero_support_top10']=round(float((~np.isin(c.top[:,:10],bank.d)).mean()),7)
  rows.append(row)
 table(report,rows)
 if not tiny and name in ('prot0','family1'):
  diag=REPORT/(outname+'_supported.tsv');table(diag,supported_eval(p,cols));files.append(diag)
 write(outspec,dict(identity=identity,nn=identity_block['ligand_search'],seconds=round(time.time()-start,2),trace=trace,files={f.name:sha(f)for f in files},utc=time.strftime('%FT%TZ',time.gmtime())))
 stamp('verified',outname,round(time.time()-start,1),'s')
def worker(name,tiny=False):
 assert name in PANELS
 if LOCAL and not tiny:raise RuntimeError('Large runs require a scheduled batch worker')
 device='cpu'if tiny else 'cuda'
 torch.set_num_threads(min(TH,6))
 if device=='cuda':
  assert torch.cuda.is_available()
  torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
  torch.set_float32_matmul_precision('high')
 p=panel(name);f=training(p);stamp('outer',name,bank_id(f),len(f['tr']))
 jobs=prepare(name,f,device,tiny=tiny,count=20 if tiny else 4096)
 models,trees=build_models(name,jobs,device,tiny);gc.collect()
 if device=='cuda':torch.cuda.empty_cache()
 follow=['offaxis_c34_clean']if name=='offaxis'and not tiny else []
 for which in [name]+follow:
  v=p if name==which else panel(which)
  assert bank_id(v)==bank_id(f)
  assert not np.intersect1d(axis()['seq_group'][v['hold']],axis()['seq_group'][v['target']]).size
  predict(v,models,trees,device,tiny)
  gc.collect()
  if device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':
 tasks=[s for s in sys.argv[1:]if not s.startswith('--')]or [PANELS[SLOT-1]]
 for name in tasks:worker(name,'--smoke'in sys.argv)

