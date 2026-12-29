"""Self-contained CPU replay of the integrated orders. Does not read development responses."""
from pathlib import Path
import argparse,json,hashlib,sys,zipfile
import numpy as np
HERE=Path(__file__).resolve().parent
ENGINE=HERE.parent/'engine'
sys.path.insert(0,str(ENGINE))
from semantic_runtime18 import Transfer,torch
import series_rare_api18 as api
from series_dense_io18 import pin,sha,stamp,read,load,text
TORCH='5b7436053af4d3ce8aed0901f199f6c5b92af195f1e89b7cf548f608bcecfe63'
NOM='42cc0e37fd07c14bfa8f5930cc6aad12a1ec3f407fdd60da655aa525591ad16b'
ARM='094c86884bee304f2c815f2a8f4c0bc7b1c395722e3a83d23ce5060fb0e08aab'
CLOCK='5370ae79246190e84999ee75f247134132ce7f6523e990cb12657d7492f577b8'
PEERS='c096c8350dffdb1a0ce838abcc3dcd98ea6e7c25a551c06af570fe4cd341693c'
ROSTER='ce287d5b6f15889c9f10d92136c3643cdab012711f4848dacd1d161ba7e8a894'
VIEWS='395386ba0fc91c21475ccdd7381db8bb2e8c032c355fc9aa8d713b89b569babd'
ORIGINAL='e73d3bc9b1f3716c6091f038cac5362da7e6b3a72cffdcc29cd79e8599f6b0fa'
FORM={
 'offaxis':('f3c64a0ad20fba1acfba035f4da6ec876a818780eb63c991b0ec28aaefd9905f','2ce9797fc565686be73ff2b1d90270eb552a9cdd2191fe3e83955a9e29d86699'),
 'supported_late':('1961634b30745257e62eb27be3a2ea7f5473de07516784c223355177c133489b','782f5f0249278e98b9d7af0be6de1d15076c1112a21f503c3898f708e43e1efd')}
BASE=('sure_head','early_head','sure_pair','sure_full','early_strict')
JOINT=('agreement','broad_spare')
def path_read(a,paths):
 for path,h in paths.items():
  f=a/Path(path.replace('\\','/'));pin(f,h)
def history(a):
 h=load(pin(a/'publication/journal/route_embeddings_v1.json',TORCH))
 assert len(h['files'])==11
 path_read(a,h['files'])
 return a/'publication/models/transfer/route_embeddings_v1'
def vectors(a,name,origin):
 h,f=FORM[name]
 ensemble=pin(a/f'publication/results/horizon/2023_05/{name}.npz',f)
 features=pin(a/f'evaluation/{name}_features.npz',h)
 index=read(ensemble,'origin')['origin']
 n=len(index);assert n==(2951 if name=='offaxis'else 45119)
 assert np.array_equal(index,np.arange(n))
 assert len(np.unique(origin))==len(origin)and origin.min()>=0 and origin.max()<n
 np.testing.assert_array_equal(index[origin],origin)
 assert read(features,'valid')['valid'][origin].all()and (np.diff(origin)>0).all()
 def rows(file,key,shape,dtype):
  with zipfile.ZipFile(file)as z,z.open(key+'.npy')as stream:
   fmt=np.lib.format
   version=fmt.read_magic(stream);assert version==(1,0)
   size,fortran,typ=fmt.read_array_header_1_0(stream)
   assert size==shape and not fortran and typ==np.dtype(dtype)
   for i in range(0,n,768):
    count=min(768,n-i)
    buf=stream.read(int(count*np.prod(shape[1:])*typ.itemsize))
    yield i,np.frombuffer(buf,typ).reshape((count,*shape[1:]))
   assert not stream.read(1)
 src=rows(features,'molecule',(n,384),'f4')
 order=rows(ensemble,'ids',(n,64),'i2')
 field=rows(ensemble,'x',(n,64,25),'f2')
 total=0
 for (j,m),(k,t),(h,x)in zip(src,order,field,strict=True):
  assert j==k==h
  i=np.flatnonzero((origin>=j)&(origin<j+len(m)))
  if not len(i):continue
  o=origin[i]-j;total+=len(i)
  yield j,i,m[o],t[o,:8],x[o,:8]
 assert total==len(origin)
def registration(a):
 reg=read(pin(a/'evaluation/broad_joint/registration.npz',ROSTER),'origin','sources','cluster','direct_reps')
 origin=reg['origin'];ads=reg['sources']==0
 assert len(ads)==47751 and ads.sum()==2651
 clock=read(pin(a/'registry/panel_placement/role_shift/aligned.npz',ARM),'arm','origin','known',*BASE)
 peers=read(pin(a/'remote/publication/results/broad_joint/peers.npz',PEERS),'ids','scores','methods')
 j=peers['methods'].tolist().index('mixed')
 p=peers['ids'][:,j].copy();s=peers['scores'][:,j].copy();del peers
 views=read(pin(a/'registry/union_place/inputs.npz',VIEWS),'standard','shared','queue','arm','origin')
 orders=read(pin(a/'remote/publication/results/library_response/series_context/mixed/ranks.npz',ORIGINAL),'index',*JOINT)
 rates=read(pin(a/'publication/models/market/rates.npz',CLOCK),'known','site_counts','cover_standard_counts')
 for x in (clock,views):
  np.testing.assert_array_equal(ads,x['arm']);np.testing.assert_array_equal(origin,x['origin'])
 np.testing.assert_array_equal(clock['known'],rates['known'])
 np.testing.assert_array_equal(orders.pop('index'),np.arange(len(ads)))
 prior=api.prepare(rates['site_counts'],rates['cover_standard_counts'])
 ctx=dict(reps=reg['direct_reps'],group=reg['cluster'],shared=views['shared'][:,:3],
          standard=views['standard'][:,:3],peers=p,weights=s)
 locked=load(pin(HERE/'conditional/infrequency/proof.json',NOM))
 reference=load(pin(HERE/'conditional/priority/proof.json',locked['controls']))
 cfg=reference['forecasts']['mixed']
 ref=cfg['control']
 for key,tag in [('peers','graph'),('weights','weights'),('group','exclusions'),('reps','members')]:
  assert stamp(ctx[key])==ref[tag],tag
 original=load(pin(HERE/'conditional/portfolio/proof.json','c937b9052d4040b7e3d71649b27552a122620f42dcf616c1996dd395c5b43d01'))
 assert stamp(ctx['shared'].astype('i2'))==original['votes']['shared']
 assert stamp(ctx['standard'].astype('i2'))==original['votes']['standard']
 raw={k:clock[k]for k in BASE}|orders
 for name,order in raw.items():assert stamp(order)==cfg['predictions'][name]['full']
 return origin,ads,clock['known'],raw,ctx,prior,locked['anchors']['mixed'],views['queue']
def group(terms,ix):
 return {k:v[ix]if k in ('weights','peers')else v for k,v in terms.items()}|{'origin':ix}
def store(d,name,result,proof):
 d.mkdir(parents=True,exist_ok=True);file=d/(name+'.npz')
 if file.exists():
  with np.load(file)as z:
   assert set(z.files)==set(result)
   for k,v in result.items():np.testing.assert_array_equal(v,z[k])
 else:
  with file.open('xb')as g:np.savez_compressed(g,**result)
 proof['file']=sha(file)
 print(name,proof['file'],file.stat().st_size,flush=True)
 card=d/(name+'.json')
 if card.exists():assert load(card)==json.loads(json.dumps(proof))
 else:text(card,proof)
def run(a,write):
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 origin,off,known,raw,ctx,prior,approved,queue=registration(a)
 app=Transfer(history(a),known)
 results=dict(origin=origin,arm=off,known=known)
 cfg=dict(api=sha(Path(api.__file__)),control=NOM,clock=CLOCK,placement=ARM,views=VIEWS,models=TORCH,source=FORM,peers=PEERS,
   engine=sha(ENGINE/'semantic_runtime18.py'),script=sha(Path(__file__)),registration=ROSTER,joint=ORIGINAL,
   fields={},shape=[len(off),10],device='cpu',threads=2,unfamiliar_checks=0,singleton=0)
 for arm in raw:
  methods=('local_deadline',)if arm in BASE else ('peers_deadline','endorsed_deadline','local_deadline')
  for m in methods:results[arm+'__'+m]=np.full_like(raw[arm],-1)
 for name in FORM:
  ids=np.flatnonzero(off==(name=='offaxis'))
  for j,i,m,t,x in vectors(a,name,origin[ids]):
   ix=ids[i]
   s=app.project(m,t,x);context=group(ctx,ix)
   for anchor,arr in raw.items():
    values=api.predict(arr[ix],~known,s,ctx['shared'][ix],ctx['standard'][ix],prior,context=context if anchor in JOINT else None)
    for method,pred in values.items():
     key=anchor+'__'+method
     if key in results:results[key][ix]=pred
   if not j:
    for item in (0,min(13,len(ix)-1),len(ix)-1):
     u=np.array([ix[item]]);r=np.array([item])
     f=app.project(m[r],t[r],x[r])
     for anchor in ('early_strict','agreement','broad_spare'):
      values=api.predict(raw[anchor][u],~known,f,ctx['shared'][u],ctx['standard'][u],prior,context=group(ctx,u)if anchor in JOINT else None)
      for method,pred in values.items():
       key=anchor+'__'+method
       if key in results:np.testing.assert_array_equal(results[key][u],pred);cfg['singleton']+=pred.size
   if j%7680==0:print(name,j+len(ix),flush=True)
  del m,t,x
  for key,v in results.items():
   if '__'not in key:continue
   arm,method=key.split('__')
   old=raw[arm][ids];y=v[ids]
   assert np.array_equal(np.sort(old,1),np.sort(y,1))and np.array_equal(known[old],known[y])
   np.testing.assert_array_equal(old[known[old]],y[known[old]])
   if name=='offaxis':
    assert stamp(y)==approved[arm][method],(key,stamp(y),approved[arm][method])
    cfg['unfamiliar_checks']+=y.size
 for k,q in raw.items():results[k]=q
 for k,v in results.items():cfg['fields'][k]=dict(sha256=stamp(v),dtype=str(v.dtype),shape=list(v.shape))
 print('verified',cfg['unfamiliar_checks'],cfg['singleton'],flush=True)
 if write:store(a/'evaluation/broad_joint/rarity','orders',results,cfg)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25')
 parser.add_argument('--write',action='store_true');opts=parser.parse_args()
 run(opts.root,opts.write)

