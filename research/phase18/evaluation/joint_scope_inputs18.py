"""Archive ledger for matched Joint background replay. No outcome access."""
from pathlib import Path
import hashlib,os,json,argparse,sys,time
from types import SimpleNamespace as Row
import numpy as np
HERE=Path(__file__).resolve().parent
ENGINE=HERE.parent/'engine'
sys.path.append(str(ENGINE))
ROOT=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'
BOOK=HERE/'joint_scope_inputs.json'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
ARMS=('offaxis','supported_late')
MODES=('mixed','forward')
ANCHORS=('agreement','broad_spare')
SLOTS=8
FIXED=('joint_scope_inputs18.py','VOTER_REPLAY_PLAN.md','joint_voter_scope18.py','joint_broad_identity18.py',
       'joint_lineage18.py','joint_panel_response18.py','joint_panel_lane18.py','joint_panel_policy18.py',
       'joint_context18.py','joint_context_vote18.py','first_ballot18.py','series_route_api18.py','series_route18.py',
       'series_rare_api18.py','series_rare18.py')
ENGINES=('semantic_policy18.py','semantic_runtime18.py')
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def sha(path):
 with path.open('rb')as file:return hashlib.file_digest(file,'sha256').hexdigest()
def pin(f,h):
 if sha(f)!=h:raise ValueError('Digest mismatch '+str(f))
 return f
def load(f):return json.loads(f.read_text('utf8'))
def read(f,*keys):
 with np.load(f,allow_pickle=False)as x:return {k:x[k]for k in (keys or x.files)}
def text(f,record):
 if f.exists():assert load(f)==record
 else:
  f.parent.mkdir(parents=True,exist_ok=True)
  with f.open('x',encoding='utf-8',newline='\n')as out:json.dump(record,out,sort_keys=True,ensure_ascii=True,indent=1,allow_nan=False);out.write('\n')
def save(f,fields):
 if f.exists():
  prev=read(f)
  assert set(prev)==set(fields)
  for k,x in fields.items():np.testing.assert_array_equal(prev[k],x)
  return
 tmp=f.with_suffix('.pending'+str(os.getpid()))
 f.parent.mkdir(parents=True,exist_ok=True)
 with tmp.open('xb')as h:np.savez(h,**fields)
 tmp.replace(f)
def roots(local=False):
 a=ROOT if local else Path(os.environ['RUN'])
 r=a/'remote'if local else a
 w=a if local else a/'workstation'
 i=a if local else a/'inputs'
 return dict(personal=w,queries=w/'evaluation/broad_joint',data=i/'evaluation',results=r/'publication/results/library_response')
def output(local=False):return roots(local)['results']/'voter_comparison'
def log(slot,local=False):return output(local)/f'block{slot}.json'
def locate(book,key,local=False):
 name,k=key.split('/',1)
 return pin(roots(local)[name]/k,book['files'][key])
def define():
 assert sha(HERE/'joint_voter_scope18.py')=='076db43a5735809f368983e472e26321d83a596ce3c64064cc375f626ac7bc0e'
 w=roots(True);q=w['queries'];p=w['personal']/'publication';l=w['results']
 code={k:sha(HERE/k)for k in FIXED}
 engines={k:sha(ENGINE/k)for k in ENGINES}
 files={};notes={}
 def note(path):
  notes[path.relative_to(ROOT).as_posix()]=sha(path)
  return load(path)
 def asset(name,path,signature):
  f=w[name]/path
  if f.exists():pin(f,signature)
  else:assert name=='results'and path=='direct/forward.npz'
  files[name+'/'+path]=signature
 for key in ('orders','forward','peers'):
  j=note(q/f'rarity/{key}.json')
  asset('queries',f'rarity/{key}.npz',j['data']if key=='peers'else j['file'])
 order=note(q/'rarity/orders.json')
 asset('personal','registry/union_place/inputs.npz',order['views'])
 asset('personal','publication/models/market/rates.npz',order['clock'])
 for k,(a,b)in order['source'].items():
  asset('data',k+'_features.npz',a)
  asset('personal',f'publication/results/horizon/2023_05/{k}.npz',b)
 model=note(p/'journal/route_embeddings_v1.json')
 assert sha(p/'journal/route_embeddings_v1.json')==order['models']and len(model['files'])==11
 for k,h in model['files'].items():asset('personal',k.replace('\\','/'),h)
 selection=note(q/'scorecard/packet.json')
 asset('queries','scorecard/independent.npz',selection['files']['independent'])
 first=note(q/'first_study/local.json')
 assert first['axis']==AXIS
 asset('queries','first_study/local.npz',sha(q/'first_study/local.npz'))
 for mode in MODES:
  v=note(l/f'series_context/{mode}/orders.json')
  asset('results',f'series_context/{mode}/ranks.npz',v['data'])
  asset('results',f'direct/{mode}.npz',note(l/f'direct/{mode}.json')['data'])
  asset('queries',f'forecasts/{mode}.npz',note(q/f'forecasts/{mode}.json')['data'])
  for tag,h in v['source']['views'].items():asset('personal',f'publication/results/horizon/aggregate_{tag}.npz',h)
 return dict(axis=AXIS,code=code,engine=engines,files=files,records=notes)
def verify():
 d=load(BOOK)
 assert d['axis']==AXIS and set(d['code'])==set(FIXED)and set(d['engine'])==set(ENGINES)
 for k,h in d['code'].items():pin(HERE/k,h)
 for k,h in d['engine'].items():pin(ENGINE/k,h)
 return d
def span(slot):
 assert 1<=slot<=SLOTS
 mode='forward'if slot>6 else'mixed'
 n,width,index=(24495,2,slot-7)if slot>6 else(47751,6,slot-1)
 return mode,index*n//width,(index+1)*n//width
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Require assertions')
 x=define();text(BOOK,x);verify();print('registered',len(x['files']),sha(BOOK))

