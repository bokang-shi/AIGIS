"""Signed materialization and development evaluation for same-fold fusion."""
from set_results18 import *
from pair_results18 import PAIR_ROOT,checked
from set_mix18 import propose
from set_reduce18 import pp

POOL=BASE/'remote/publication/setpool'
sys.path.insert(0,str(H.parent/'engine'))

def setpool(s,m,ids,b):
 sets=[signed_run(BASESET,slot,m)for slot in (range(1,25)if s.name in HELD else (6,12,18,24))if (slot%6!=0)==(s.name in HELD)]
 pairs=[checked(PAIR_ROOT,slot,m)for slot in (range(1,13)if s.name in HELD else(6,12))if (slot%6!=0)==(s.name in HELD)]
 runs=sets+pairs
 seen=np.zeros(s.n,bool);output={};sources=[]
 for fold in (range(5)if s.name in HELD else[5]):
  root=POOL/f'fold{fold}'
  card=root/'ready.json';note=sm.load(card)
  a=note['spec']
  assert a['slot']==fold+1 and a['fold']==fold and a['projection']==pp.PROJECTION and a['manifest']==sm.CERT
  assert a['code']==sha(H/'set_reduce18.py')
  assert a['source']==[sha(path/'ready.json')for path,_,rec in runs if rec['fold']==fold]
  path=root/(s.name+'.npz')
  assert sha(path)==note['files'][path.name]
  data=load(path)
  ix=np.flatnonzero(s.fold==fold)if fold<5 else np.arange(s.n)
  sm.same(ix,data['index']);sm.same(s.back[ix],data['query_origin'])
  assert str(data['axis_sha256'])==FULL and str(data['source_sha'])==s.source and str(data['input_sha'])==m[s.name]['hash']
  assert str(data['ids_sha'])==sm.stamp(ids[ix])and str(data['breadth_sha'])==sm.stamp(b[ix])
  assert not seen[ix].any();seen[ix]=True
  for key,k in [('set_logits','neural'),('set_aux','aux'),('pair_linked','pair'),('pair_control','pair_control'),('prior','prior')]:
   part=data[key];assert np.isfinite(part).all()
   if k not in output:output[k]=np.empty((s.n,)+part.shape[1:],dtype=part.dtype)
   output[k][ix]=part
  sources.append(dict(fold=fold,job=note['job'],receipt=sha(card),pool=sha(path)))
  del data
 assert seen.all()
 return output,sources

def known_prior(s,ids,m):
 # Rebuild the same direct chemical priority without loading neural features.
 from known18 import known_bank
 v=load(sm.ARCH/f'admission/chem_{s.name}.npz','ids','features')
 start=0;values=[]
 for entry,size,h in m[s.name]['blocks']:
  p=sm.ARCH/'seats'/s.name/entry
  assert sha(p)==h
  sl=slice(start,start+size)
  z=load(p,'x','columns','ids')
  b=known_bank(z,v['ids'][sl],v['features'][sl])
  raw=np.full((size,sm.L),-1.,'f')
  raw[:,:12]=b['order']['combined'][:,:12];raw[:,24:]=b['order']['combined'][:,12:]
  raw[ids[sl]<0]=-1.
  rank=1+np.argsort(np.argsort(-raw,axis=1,kind='stable'),axis=1,kind='stable')
  rank[:,12:24]=np.arange(1,13)
  values.append(rank.astype('i1'))
  start+=size
 return np.concatenate(values)

def evidence(s,m,ids,b,mode):
 name=s.name
 root=PUB/'results/staged'
 archive=root/f'{name}.npz';raw=root/f'{name}_confidence.npz'
 receipt=journal('staged_'+name,raw)
 assert sha(archive)==m[name]['staged']and receipt['source']['source']==s.source and receipt['source']['axis']==FULL
 base=load(archive,'chemical_combined','chemical_sharp','query_origin','fold')
 conf=load(raw,'ids','values','union_ids','union_scores','fields','query_origin','fold')
 sm.same(s.back,base['query_origin']);sm.same(s.back,conf['query_origin'])
 sm.same(base['fold'],conf['fold'])
 if name in HELD:sm.same(s.fold,conf['fold'])
 assert list(conf['fields'])==['reported','conditional','recovered']
 assert np.array_equal(ids[:,:24],conf['ids'].reshape(s.n,24))
 files=sorted((PUB/'results/ligands'/s.name).glob('b*.npz'))
 sims=[]
 for f in files:
  v=load(f,'sim','ref')
  assert str(v['ref'])==s.source
  sims.append(v['sim'][:,0,0].astype('f'))
 nearest=np.concatenate(sims)
 assert len(nearest)==s.n and np.isfinite(nearest).all()
 src=dict(name=name,archive=sha(archive),confidence=sha(raw),source=s.source,
  ligands=hashlib.sha256(''.join(sha(f)for f in files).encode()).hexdigest())
 out=dict(ids=ids,base=b,combined=base['chemical_combined'],sharp=base['chemical_sharp'],
     nearest=nearest,first=(conf['ids'],conf['values']),union=(conf['union_ids'],conf['union_scores']))
 if mode=='consensus':
  terms,sources=setpool(s,m,ids,b)
  src['pooled']=sources
  out.update(terms)
 else:out['prior']=known_prior(s,ids,m)
 # Check direct-only legacy chemistry alignment over every row.
 mask=(ids>=0)&sm.ROLES[None,:]
 ix=np.argsort(np.where(mask,out['prior'],127),axis=1,kind='stable')[:,:10]
 sm.same(np.take_along_axis(ids,ix,1),out['combined'])
 return out,src
def chunk(d,sl):
 return {k:tuple(x[sl]for x in v)if isinstance(v,tuple)else v[sl] for k,v in d.items()}

def contact_state(s,raw,proof):
 from atlas_policy18 import rule
 name=s.name
 path=PUB/'results/atlas'/name/'strict_corrected.npz'
 real=journal('confirmed23_strict_'+name,path)
 p=PUB/f'results/atlas/policy/{name}.npz'
 card=journal('atlas_decision_'+name,p)
 assert card['policy']==sha(H.parent/'engine/atlas_policy18.py')
 assert str(real['query'])==card['roster']==sha(OUT/f'{name}.npz')
 assert card['pins'][:3]==[sha(PUB/f'results/switch/{name}.npz'),proof['archive'],proof['ligands']]
 contact=load(path,'values','unsupported','extra_values','nearest','omitted')
 base=load(p,'distinct','distinct_prior','distinct_first','distinct_mid','distinct_mixed')
 z,pre,acts=rule(raw['combined'],raw['base'],s.direct,raw['nearest'],contact)
 sm.same(base['distinct'],z);sm.same(base['distinct_prior'],pre)
 for k in ('first','mid','mixed'):sm.same(base['distinct_'+k],acts[k])
 return contact,z,dict(contact=sha(path),policy=sha(p),code=card['policy'])

def run_rules(s,d,limit=0,callback=propose):
 n=limit or s.n
 out={}
 for k in range(0,n,512):
  sl=slice(k,min(k+512,n))
  z=callback(**chunk(d,sl),direct=s.direct)
  if not out:out={k:np.empty((n,10),'i2')for k in z}
  assert set(out)==set(z)
  for k,v in z.items():out[k][sl]=v
 ix=np.array([0,n-1,n//2,n//2,0])
 repeat=callback(**chunk(d,ix),direct=s.direct)
 for k,v in repeat.items():sm.same(v,out[k][ix])
 return out


def alongside(s,d,p,contact):
 from atlas_policy18 import rule,insert
 result={}
 for key,v in p.items():
  z,pre,act=rule(d['combined'],v,s.direct,d['nearest'],contact)
  result['distinct_'+key]=z
  # Keep the model's mixed list except for the same documented entry.
  cand=contact['unsupported'][:,0]
  a=insert(v,act['first'],0,cand)
  z=insert(a,act['mid'],4,cand)
  result['overlay_'+key]=z
 return result

def evaluate(name,m,mode):
 s,ids,b=validated_roster(m,name)
 d,proof=evidence(s,m,ids,b,mode)
 start=time.time()
 orders=run_rules(s,d)
 cite={'breadth':b}
 if name in ('offaxis',SUP):
  contact,ref,receipt=contact_state(s,d,proof)
  proof['contacts']=receipt
  cite['distinct']=ref
  orders.update(alongside(s,d,orders,contact))
 stamp('ordered',name,len(orders),round(time.time()-start,2))
 result=[]
 sub=subpanels(s,True)
 for k,z in {**cite,**orders}.items():
  assert z.shape==(s.n,10) and z.min()>=0 and z.max()<AXIS and (np.diff(np.sort(z,axis=1),axis=1)>0).all()
  result.extend(metrics(s,k,z,sub,mode if k in orders else 'original'))
 for k in [PRIMARY(name),'dual_study','absent_and_novel']:
  selection=[x for x in result if x['scope']==k]
  if not selection:continue
  leaders=sorted(selection,key=lambda x:x['map_all'],reverse=True)[:3]
  stamp('lead',k,[(v['policy'],round(v['map_all'],6),v['A10'],v['W10'],v['both_hits'])for v in leaders])
 out=DEST/('mix_'+mode);out.mkdir(exist_ok=True,parents=True)
 fn=out/(name+'.npz')
 sm.save(fn,**orders,query_origin=s.back,source_sha=s.source,axis_sha256=FULL,mode=mode)
 tsv(out/(name+'.tsv'),result)
 logjson(out/(name+'.json'),dict(mode=mode,panel=name,proof=proof,guard=GATE_SHA,
    input=sm.CERT,axis=FULL,library=sha(H/'set_mix18.py'),code=sha(H/'mix_results18.py'),
    shared=sha(H/'set_results18.py'),predictions=sha(fn),results=sha(out/(name+'.tsv'))))

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--mode',choices=['control','consensus'],required=True)
 ap.add_argument('panels',nargs='*')
 opt=ap.parse_args()
 m=signature()
 for name in opt.panels or NAMES:
  assert name in NAMES
  evaluate(name,m,opt.mode)
  gc.collect()
if __name__=='__main__':main()

