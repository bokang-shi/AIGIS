"""Verify and quantify prespecified independent fixed-catalogue live outputs.

Only the frozen supported_late development panel is authorized here. A missing
nomination is a missed opportunity. An unreported association is never a
measured weak association. Scores do not use a ligand's known response.
"""
from bench import *
from policy18 import RETAINED
import argparse
PANEL_HASH='4e92b86890e8135c536a9825b56b70347109680e5c1ed06d2693f9f527f077fc'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
REF_HASH='6173ccf28d3ffa74be5d5390b870a445d4a3a029d4f83054a3889612af603d4c'
WTS='4628d52bc2c1d141a8379cfaf2eee484b49e1667dc06d347099902827c3f6961'
DONOR='06584b1b534086a3d9f43369b20e862983fa418e1c57bb4973f5f15d5136575d'
INPUT=RUN/'inputs' if ON_CX3 else B.parent
ROUTES=('incumbent','review','base_joint','chem_conditioned','base_confidence')+RETAINED
METHODS=ROUTES+('dose_ids',)
def panel():
 path=INPUT/'evaluation/supported_late.npz'
 assert sha(path)==PANEL_HASH
 d=read(path,'q','t','y','focus','exact','novel','report_pair','report_doc','report_year','report_endpoint','frozen','panel',
        'axis_sha256','scaffold_group','query_group','doc_weight','acc','seq_sha256','year')
 assert str(d['panel'])=='supported_late'and bool(d['frozen'])and str(d['axis_sha256'])==AXIS
 assert d['report_year'].min()==2024 and d['report_year'].max()==2025
 v=read(INPUT/'registry/full/axis.npz','axis_sha256','t','legacy_ok','legacy_to_row','acc','seq_sha256')
 assert len(v['t'])==20429 and str(v['axis_sha256'])==AXIS
 assert np.array_equal(d['acc'],v['acc'][d['t']])and np.array_equal(d['seq_sha256'],v['seq_sha256'][d['t']])
 historical=v['t'][d['t']];assert (historical>=0).all()and np.array_equal(v['legacy_to_row'][historical],d['t'])
 bank=read(BANK/'bank_later.npz','sparse','ok')
 assert np.array_equal(bank['ok'],v['legacy_ok'])and bank['ok'].sum()==2117
 valid=bank['ok'][historical]
 q=d['q'];y=d['y']
 assert len(q)==54102 and np.array_equal(np.unique(q),np.arange(45119))and len(d['scaffold_group'])==45119
 assert y.sum()==43719 and (~valid).sum()==2836 and y[~valid].sum()==2050
 return dict(d,legacy=historical,eligible=valid,**bank)
def fileset(mode,start,stop):
 perm=np.random.default_rng(181226).permutation(45119);idx=perm[start:stop];chosen={}
 input_dir=OUT/'live'/mode
 if not ON_CX3 and not input_dir.exists():input_dir=B.parent/'remote/results/fixed/live'/mode
 for p in sorted(input_dir.glob('batch_*.npz')):
  _,a,b=p.stem.split('_');a=int(a);b=int(b)
  if b<=start or a>=stop:continue
  if a in chosen or a<start or b>stop:raise ValueError('overlapping or partial saved blocks')
  chosen[a]=b,p
 src=sha(HERE/'live18.py')
 manifest={};out={};offset=start;duration=0.
 for a,(b,p)in sorted(chosen.items()):
  assert a==offset and a<b
  z=read(p,'source_sha','axis_sha256','archive_sha','donor_sha','reference','implementation','seconds',
          *METHODS,'rows','native','nominees','source','conditional','active','weak','measured')
  for k,v in dict(source_sha=PANEL_HASH,axis_sha256=AXIS,archive_sha=WTS,donor_sha=DONOR,reference=REF_HASH,implementation=src).items():
   if str(z.pop(k))!=v:raise ValueError('batch provenance mismatch '+p.name+' '+k)
  assert np.array_equal(z['rows'],perm[a:b]);offset=b
  duration+=float(z.pop('seconds'))
  manifest[p.name]=sha(p)
  for k,x in z.items():
   if k not in out:out[k]=np.empty((len(idx),)+x.shape[1:],x.dtype)
   assert x.shape[0]==b-a and out[k].dtype==x.dtype
   out[k][a-start:b-start]=x
 if offset!=stop:raise ValueError('missing required live blocks')
 assert np.array_equal(out['rows'],idx)
 return out,manifest,duration
def prepare(panel,index):
 assert np.unique(index).size==len(index)
 pos=np.full(45119,-1,'i4');pos[index]=np.arange(len(index))
 r=pos[panel['q']];ii=r>=0
 selected={k:panel[k][ii] for k in ['legacy','y','eligible','exact','focus','novel']}
 selected['q']=r[ii]
 pair=panel['report_pair'];valid=ii[pair]
 orig=np.flatnonzero(ii)
 inv=np.searchsorted(orig,pair[valid]);assert np.array_equal(orig[inv],pair[valid])
 selected['doc']=panel['report_doc'][valid];selected['doc_pair']=inv
 selected['ep']=panel['report_endpoint'][valid]
 selected['w']=panel['doc_weight'][index]
 return selected
def frame(p,d,index,mask):
 q=d['q'][mask];t=d['legacy'][mask];y=d['y'][mask]
 sign=np.zeros((len(index),TGT),'i1');sign[q,t]=2*y-1
 assert np.count_nonzero(sign)==len(y)
 return dict(q=index,orig=None,signed=sign,groups=p['scaffold_group'][index],sparse=p['sparse'],ok=p['ok'],
   n=np.bincount(q[y>0],minlength=len(index)),nw=np.bincount(q[y==0],minlength=len(index)))
def validate_outputs(v,ok):
 n=len(v['rows'])
 for k,w in (('native',72),('nominees',208)):
  x=v[k]
  assert x.shape==(n,w)
  validate(x,ok,pad=True)
 assert np.array_equal(v['nominees'][:,:72],v['native'])
 assert (v['source']>=0).all()and (v['source']<=8).all()and np.array_equal(v['source']>0,v['nominees']>=0)
 for k in METHODS:
  x=v[k];validate(x,ok);assert x.shape==(n,10)
 for k in ('active','measured','weak','conditional'):
  x=v[k];assert x.shape==(n,208)and np.isfinite(x).all()
 for k in RETAINED:
  base,kind=k.split('__')
  width=6 if kind=='protect'else 5
  assert np.array_equal(v[k][:,:width],v[base][:,:width])
  additions=~(v[k][:,:,None]==v[base][:,None,:]).any(2)
  assert np.all(additions.sum(1)<=(1 if kind=='protect'else 2))
def delivery(a,d,v,scope):
 x=v['nominees'];s=v['source']
 y=labels(a,x)
 n=a['n'];nw=a['nw'];positive=n>0
 def record(tag,labelled,count):
  active=(labelled>0).sum(1);weak=(labelled<0).sum(1)
  return dict(scope=scope,stage=tag,queries=len(n),positive=int(positive.sum()),active_available=n.sum(),weak_available=nw.sum(),
   observed_active=active.sum(),observed_weak=weak.sum(),unreported_or_outside_subset=count-active.sum()-weak.sum(),
   ideal_map=float(np.mean((active.clip(0,10)/n.clip(1))[positive]))if positive.any()else None,
   any_active=int((active>0).sum()),measured=int((labelled!=0).sum()),slots=count)
 for end in (32,72,176,208):
  yield record('nominated_'+str(end),y[:,:end],np.count_nonzero(x[:,:end]>=0))
 for code in range(1,9):
  keep=s==code
  yield record('source_'+str(code),np.where(keep,y,0),int(keep.sum()))
 for k in METHODS:
  yield record('delivered_'+k,labels(a,v[k]),v[k].size)
def documents(a,v,d,scope,mask):
 # Mean per document after each compound has been scored once. This is a
 # sensitivity check for document concentration on the sampled compounds.
 pairs=d['doc_pair'];rows=d['q'][pairs];doc=d['doc'];keep=mask[pairs]&(a['n'][rows]>0)
 if not keep.any():return
 codes=np.unique(np.stack([doc[keep],rows[keep]],axis=1),axis=0);who=codes[:,1]
 docs,ix=np.unique(codes[:,0],return_inverse=True);ix=ix.ravel();den=np.bincount(ix)
 def per_doc(m):return np.bincount(ix,weights=m[who])/den
 for ref in ('incumbent','review'):
  refmap=per_doc(metrics(a,v[ref])['map10'])
  for name in ('review',)+RETAINED:
   if ref==name:continue
   vals=per_doc(metrics(a,v[name])['map10']);delta=vals-refmap
   yield dict(scope=scope,name=name,reference=ref,docs=len(docs),assignments=len(who),n=len(np.unique(who)),map10=vals.mean(),
    difference=delta.mean(),win=np.count_nonzero(delta>0),tie=np.count_nonzero(delta==0),loss=np.count_nonzero(delta<0),
    median=np.median(delta),max_n=den.max())

def assess(panel,v,kind):
 validate_outputs(v,panel['ok'])
 records=[];flow=[];sensitivity=[];recovery=[];denominators=[]
 index=v['rows'];d=prepare(panel,index)
 cases={'all_reported':np.ones(len(d['y']),bool),'eligible':d['eligible'],
  'eligible_exact_biochemical':d['eligible']&d['focus']&d['exact'],'eligible_novel':d['eligible']&d['novel']}
 for scope,mask in cases.items():
  a=frame(panel,d,index,mask);sub=a['n']+a['nw']>0
  denominators.append(dict(scope=scope,queries=len(index),reported=int(sub.sum()),active_query=int((a['n']>0).sum()),
   active_pairs=a['n'].sum(),weak_pairs=a['nw'].sum(),mixed_queries=((a['nw']>0)&(a['n']>0)).sum(),
   active_ineligible=np.sum((d['y']==1)&~d['eligible']&mask),weak_ineligible=np.sum((d['y']==0)&~d['eligible']&mask)))
  if not sub.any():continue
  for name in METHODS:
   refs=['incumbent']
   if name in RETAINED:refs+=['review']
   if '__'in name and name.split('__')[0]!='review':refs+=[name.split('__')[0]]
   for ref in refs:
    result=row(a,name,v[name],v[ref],scope=scope,mask=sub,refname=ref)
    records.append(result)
  if scope in ('all_reported','eligible'):
   flow.extend(delivery(a,d,v,scope));sensitivity.extend(documents(a,v,d,scope,mask))
   for key in ('incumbent','review')+RETAINED:
    order=v[key]
    ordered=labels(a,order)
    for w in [1,2,3,5,10]:
     hits=(ordered[:,:w]>0).sum(1);bad=(ordered[:,:w]<0).sum(1)
     support=a['n']>0
     recovery.append(dict(scope=scope,name=key,width=w,active=hits.sum(),weak=bad.sum(),
       queries=support.sum(),first_or_any=(hits>0).sum(),
       recall=(hits/a['n'].clip(1))[support].mean()if support.any()else None))
 out={'metrics':records,'coverage':flow,'curve':recovery,'denominators':denominators}
 if sensitivity:out['documents']=sensitivity
 return out
def fixture(panel):
 # Test without writing trial scores. Synthetic rankers have identical orders.
 ids=np.flatnonzero(panel['ok'])
 rows=np.random.default_rng(181226).permutation(45119)[:260]
 p=np.tile(ids[:208],(len(rows),1)).astype('i2')
 same={k:p[:,:10]for k in METHODS}
 other={k:np.zeros(p.shape,'f')for k in ['weak','active','conditional','measured']}
 v=dict(rows=rows,nominees=p,source=np.ones_like(p),native=p[:,:72],**same,**other)
 evidence=assess(panel,v,'fixture')
 for rec in evidence['metrics']:
  assert rec['changed']==0 and rec['active_delta']==0 and rec['weak_delta']==0 and rec['map10_delta']==0
 raw=read(INPUT/'evaluation/supported_late.npz','q','y')
 subset=np.isin(raw['q'],rows);truth=raw['y'][subset]
 assert evidence['denominators'][0]['active_pairs']==truth.sum()and evidence['denominators'][0]['weak_pairs']==(truth==0).sum()
 try:
  validate_outputs(dict(v,review=p[:,1:11]),panel['ok'])
 except AssertionError:pass
 else:raise ValueError('failed to detect a protected prefix change')
 log('supported live evaluator fixture passed',evidence['denominators'][0])
def evaluate(mode,start,stop):
 p=panel()
 if mode=='fixture':return fixture(p)
 v,manifest,duration=fileset(mode,start,stop)
 outputs=assess(p,v,mode)
 stem=f'live/{mode}_{start:05d}_{stop:05d}'
 paths=[table(stem+'_'+name,rows)for name,rows in outputs.items()]
 done(stem+'_assessment',paths,order='default_rng(181226).permutation(45119)',inputs=manifest,source=sha(HERE/'live18.py'),
  evaluator=sha(HERE/'live_eval18.py'),weights=WTS,donor=DONOR,panel=PANEL_HASH,reference=REF_HASH,axis=AXIS,start=start,stop=stop,
  seconds=duration,throughput=(stop-start)/duration if duration>0 else None,
  notes='Later supported development panel. Paired 95% descriptive intervals by scaffold group. Equal-weight document sensitivities use each represented compound once per document. Only all_reported includes ineligible targets in the denominator. The smoke fixture is a systems check, never a scientific result.')
 for r in outputs['metrics']:
  if r['scope']!='all_reported'or r['reference']!='incumbent':continue
  log(mode,r['name'],r['positive_queries'],r['map10'],r['active'],r['weak'])
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--mode',choices=('fixture','smoke','supported_late'),default='fixture')
 parser.add_argument('--start',type=int,default=0)
 parser.add_argument('--stop',type=int,default=4)
 args=parser.parse_args()
 if not 0<=args.start<args.stop<=45119:raise ValueError('invalid range')
 evaluate(args.mode,args.start,args.stop)

