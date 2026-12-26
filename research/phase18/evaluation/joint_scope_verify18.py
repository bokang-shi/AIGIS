"""Cross-check signed normalization comparisons against prior role and roster evidence."""
from joint_scope_inputs18 import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import csv,math,re
FOLDER=output(True)
PRIVATE=roots(True)['queries']
CODE=('joint_scope_rank18.py','joint_scope_eval18.py','joint_panel_audit18.py','series_capture_assess18.py','series_paced_post18.py','joint_panel_evidence18.py')
TABLES=('metrics','effects','exposure','receptors')
def record(doc,path,expected=None):
 if expected is not None:pin(path,expected)
 if path.is_relative_to(FOLDER):base,k=FOLDER,'remote'
 elif path.is_relative_to(HERE):base,k=HERE,'code'
 elif path.is_relative_to(ENGINE):base,k=ENGINE,'engine'
 elif path.is_relative_to(ROOT):base,k=ROOT,'runtime'
 else:raise ValueError(path)
 h=sha(path);doc[k][path.relative_to(base).as_posix()]=h
 return h
def rows(f):
 with f.open('r',encoding='utf8',newline='')as v:return list(csv.DictReader(v,delimiter='\t'))
def close(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-10),(a,b)
def valid(h):assert re.fullmatch('[a-f0-9]{64}',h),h
def declarations(doc):
 book=verify()
 for k,h in book['code'].items():record(doc,HERE/k,h)
 for k,h in book['engine'].items():record(doc,ENGINE/k,h)
 for k,h in book['records'].items():record(doc,ROOT/k,h)
 root=roots(True)
 for k,h in book['files'].items():
  n,p=k.split('/',1);f=root[n]/p
  if not f.exists():
   assert k=='results/direct/forward.npz'and h==load(f.with_suffix('.json'))['data']
   continue
  record(doc,f,h)
 sheet=record(doc,BOOK)
 code={k:record(doc,HERE/k)for k in CODE}
 return dict(axis=AXIS,book=sheet,code=code,packet=record(doc,PRIVATE/'scorecard/packet.json'),
       guard=record(doc,PRIVATE/'rarity/eligibility.npz'))
def local_counts(mode):
 active=read(PRIVATE/'rarity/peers.npz',*(mode+'_'+k for k in ('peers','weights','reps','rows')))
 rows0=active[mode+'_rows'];reps=active[mode+'_reps']
 p=active[mode+'_peers'];w=active[mode+'_weights']
 used=(p>=0)&(w>.33);size=used.sum(1).astype('i4')
 data=read(PRIVATE/'rarity/orders.npz','origin','arm','known')
 whole=np.where(size>0,len(reps)-int(mode=='mixed'),0).astype('i4')
 out=dict(index=rows0.astype('i4'),origin=data['origin'][rows0].astype('i4'),arm=data['arm'][rows0],whole_count=whole,voters_count=size)
 if mode=='mixed':
  clusters=read(PRIVATE/'rarity/peers.npz','mixed_cluster')['mixed_cluster']
  i,j=np.nonzero(used)
  n=len(reps)
  if not np.array_equal(clusters[reps],np.arange(n)):raise AssertionError('Membership order')
  x=csr_matrix((np.ones(len(i),'i4'),(clusters[i],clusters[p[i,j]])),shape=(n,n))
  m,group=connected_components(x,directed=False)
  count=np.bincount(group)
  out['component_count']=np.where(size>0,count[group[clusters]]-1,0).astype('i4')
  assert np.all(out['component_count']>=size)
  print('components',m,'largest',int(count.max()),'trust',int((size>0).sum()))
 else:
  assert np.intersect1d(reps,rows0).size==0
  assert np.isin(p[used],reps).all()
 original=read(PRIVATE/'rarity'/('orders.npz'if mode=='mixed'else'forward.npz'),*(k+'__peers_deadline'for k in ANCHORS))
 forecast=read(roots(True)['results']/f'series_context/{mode}/ranks.npz','index',*ANCHORS)
 assert np.array_equal(forecast['index'],rows0)
 for a in ANCHORS:
  out['whole_'+a+'_base']=forecast[a].astype('i2')
  out['whole_'+a+'_final']=original[a+'__peers_deadline'].astype('i2')
 return out,data['known']
def blocks(doc,source,modes):
 index={};full={}
 for mode,(v,known)in modes.items():
  full[mode]={name:digest(x)for name,x in v.items()}
  for slot in range(1,9):
   name,lo,hi=span(slot)
   if name!=mode:continue
   p=log(slot,True);r=load(p)
   assert r['source']==dict(slot=slot,mode=mode,lo=lo,hi=hi,axis=AXIS,book=source['book'],
      code=source['code']['joint_scope_rank18.py'])
   valid(r['file'])
   for k,h in r['arrays'].items():valid(h)
   for k,x in v.items():assert r['arrays'][k]==digest(x[lo:hi]),(slot,k)
   assert len(r['arrays'])==18 if mode=='mixed'else len(r['arrays'])==13
   index[p.name]=record(doc,p)
 return index,full
def assess(doc,source,stamp0,modes):
 dest=FOLDER/'assessment'
 record(doc,dest/'report.json');s=load(dest/'report.json')
 for k,h in source.items():assert s['source'][k]==h
 for m,r in stamp0.items():
  for k,h in r.items():assert s['source']['orders'][m][k]==h
 assert set(s['files'])==set(s['counts'])==set(TABLES)
 data={}
 for name,h in s['files'].items():
  path=dest/(name+'.tsv');record(doc,path,h)
  data[name]=rows(path);assert len(data[name])==s['counts'][name]
 expected=0
 for mode,(v,known)in modes.items():
  size=v['voters_count'];n=v['whole_count'];active=size>0
  masks=[size>=0,size==0,size==1,(size>1)&(size<5),size>4]
  if mode=='mixed':
   c=v['component_count'];masks.extend([active&(c<=25),(c>25)&(c<=500),c>500])
  expected+=4*(2 if mode=='mixed'else 1)*sum(int((x&y).any())for x in masks for y in (size>=0,v['arm'],~v['arm']))
 assert s['counts']==dict(exposure=expected,effects=64,receptors=158,metrics=128)
 release=HERE/'series_capture_release.json';record(doc,release)
 priors={}
 for arm,tag in [('supported_late','invariance'),('offaxis','returns')]:
  p='assessment/'+tag+'.tsv';path=roots(True)['results']/'first_library/paced/capture'/p
  record(doc,path,load(release)['remote'][p])
  for x in rows(path):
   if x['mode']in MODES and x.get('policy')in (None,'base'):
    priors[x['mode'],arm,x['anchor'],x['scope']]=x
 def index(x):return x['mode'],x['panel'],x['anchor'],x['scope']
 scores={}
 for x in data['metrics']:
  k=(*index(x),x['stage'],x['method']);assert k not in scores
  scores[k]=x
  if x['panel']=='supported_late'or(x['stage']=='final'and x['method']=='whole'):
   base=priors[index(x)]
   for name in ('queries','positive','active','weak','A','W','A1','W1','map10','recall','study','macro','targets'):
    close(x[name],base[name])
 for x in data['effects']:
  j=(*index(x),x['stage'])
  a,b=(scores[(*j,x[k])]for k in ('method','control'))
  close(a['map10'],x['map10']);close(b['map10'],x['prior'])
  close(float(a['map10'])-float(b['map10']),x['delta'])
  for field in ('A','W','A1','W1','targets','study','macro','recall'):
   close(float(a[field])-float(b[field]),x['d'+field])
  for field in ('A','W'):close(int(x['gain_'+field])-int(x['loss_'+field]),x['d'+field])
 proteins={}
 for r in data['receptors']:
  key=r['mode'],'offaxis',r['anchor'],r['scope'],'final',r['method']
  bag=proteins.setdefault(key,{})
  assert r['protein']not in bag;bag[r['protein']]=r
 for key,bag in proteins.items():
  x=scores[key];a=list(bag.values())
  close(len(a),x['proteins']);close(sum(int(r['A'])for r in a),x['A'])
  close(sum(int(r['A'])>0 for r in a),x['targets']);close(sum(float(r['credit'])for r in a),x['map10'])
 for x in data['exposure']:
  mode,arm=x['mode'],x['panel'];v,known=modes[mode]
  n=int(x['queries'])
  assert int(x['supported'])+int(x['unfamiliar'])==n*10
  assert int(x['d_supported'])==int(x['moved_direct'])==0
  assert int(x['leaders'])<=int(x['queries_changed'])<=int(x['exposed'])<=n
  assert int(x['membership'])<=int(x['queries_changed'])<=int(x['changed'])<=int(x['unfamiliar'])
  assert int(x['membership'])<=int(x['replaced'])<=int(x['changed'])
  if x['band']!='all':continue
  keep=np.ones(len(v['arm']),bool)if arm=='all'else v['arm']==(arm=='offaxis')
  assert n==keep.sum()
  close(v['voters_count'][keep].sum(),x['voters'])
  close((v['voters_count'][keep]>0).sum(),x['exposed'])
  close(v[x['method']+'_count'][keep].sum(),x['reference_members'])
  close(known[v['whole_'+x['anchor']+'_'+x['stage']][keep]].sum(),x['supported'])
 doc.update(rows=s['counts'],verified=source)
 print('verified',len(scores),'scores, all role masks and all baseline cells')
def main(stage,write):
 if not __debug__:raise RuntimeError('Assertions required')
 doc=dict(code={},remote={},runtime={},engine={},axis=AXIS,script=sha(Path(__file__)))
 base=declarations(doc)
 inputs={m:local_counts(m)for m in MODES}
 if stage=='inputs':return
 base['blocks'],prior=blocks(doc,base,inputs)
 if stage=='blocks':return
 assess(doc,base,prior,inputs)
 if write:
  f=HERE/'joint_scope_release.json';text(f,doc);print('sealed',len(doc['remote']),sha(f))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('inputs','blocks','full'),default='full')
 p.add_argument('--write',action='store_true');main(**vars(p.parse_args()))
