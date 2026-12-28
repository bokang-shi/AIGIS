"""Rebuild the two Phase XVIII crossed comparators from their signed output files."""
import os,json,hashlib,csv
from pathlib import Path
import numpy as np
from coldmetric import assess,METRICS
X=Path(os.getenv('XIX',Path.home()/'Documents/Ballester-runtime/aigis/phase19_2026-12-26'))
Z=Path(os.getenv('XVIII',X.parent/'phase18_2026-12-25'))
C=Path(os.getenv('CZ',Path(__file__).resolve().parents[2]/'cold_ceiling_2026-12-23'))
D=C/('inputs' if 'CZ'in os.environ else 'dtn')
ROOT=Path(__file__).resolve().parent
OUT=X/'results/crossed/reference'
TAGS=['bindingdb','biosnap'];SEEDS=[18331,9111,33739,79137,20261220,20261221]
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def array(f,keys=None):
 with np.load(f,allow_pickle=False)as z:return {k:z[k]for k in (keys if keys is not None else z.files)}
def save(p,**data):
 p.parent.mkdir(exist_ok=True,parents=True)
 t=p.with_suffix('.temp'+str(os.getpid()))
 with t.open('wb')as f:np.savez_compressed(f,**data)
 t.replace(p)
def table(p,rows):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def pack(tag,seed):
 path=D/(tag+'.npz');record=get(ROOT/'manifest.json')[path.name]
 assert sha(path)==record['sha256'] and seed in record['seeds']
 z=array(path,['y','drug','t','dc','tc']+[k+str(seed)for k in ('fold','primary','static')])
 for k in ('fold','primary','static'):z[k]=z.pop(k+str(seed))
 assert len(z['y'])==record['rows']
 return z
def receipt(root,tag,path,keys):
 rec=root/'journal'/(tag+'.json')
 x=get(rec)
 files={k.replace(chr(92),'/'):v for k,v in x['files'].items()}
 k,=[k for k in files if k.endswith('/'+path)]
 assert k.split('/')[0]in ('results','publication')
 f=(root.parent if root.name=='publication'else root)/k
 assert f.resolve().is_relative_to(root.resolve())and sha(f)==files[k]
 return array(f,keys),{tag+'|'+path:files[k]}
def rebuild(tag,seed):
 z=pack(tag,seed);ledger={};id=tag+'_'+str(seed)
 def old(root,r,path,keys):
  d,h=receipt(root,r,path,keys)
  if 'fold'in d:np.testing.assert_array_equal(d['fold'],z['fold'])
  ledger.update(h);return d
 def column(d,key):return d['x'][:,list(d['names']).index(key)]
 h=old(C,'readout_'+id,'oof/'+id+'.npz',['x','names','fold','sim','fam'])
 np.testing.assert_allclose(z['primary'],column(h,'primary'),rtol=1.e-6,atol=1.e-7)
 fields=dict(fold=z['fold'],primary=z['primary'],static=z['static'],equal_fusion=column(h,'equal_fusion'),sim=h['sim'],fam=h['fam'])
 if tag=='biosnap':
  def pred(k,label):
   name=k+'_'+id
   data=old(Z/'workstation/publication',name,'crossed/'+name+'.npz',['x','names','fold'])
   return column(data,label)
  fields['incumbent']=fields['equal_fusion']+.29*pred('bridge','contrast_mean')+.225*pred('transport','measured_row')
 else:
  local=np.zeros(len(z['y']));base=local.copy()
  for j in range(16):
   v=old(Z/'publication',f'cross_tab_{id}_{j%2}',f'crossed/context/{tag}/{seed}/{j}.npz',['methods','order','prediction','train'])
   idx=np.flatnonzero(z['fold']==j)
   np.testing.assert_array_equal(idx,v['order'])
   for key in ('drug','t','dc','tc'):assert not np.intersect1d(z[key][v['train']],z[key][idx]).size
   local[idx]=v['prediction'][:,list(v['methods']).index('local')]
   base[idx]=v['prediction'][:,list(v['methods']).index('balanced')]
  fields['incumbent']=fields['primary']+.5*local
  fields['historical_ap']=fields['primary']+.5*base
 f=OUT/(id+'.npz');save(f,**fields)
 vals=assess(z,fields['incumbent'][:,None],ids=z['fold']).mean(0)[0]
 print(tag,seed,vals[:2],flush=True)
 return dict(sha=sha(f),digest=ledger,auroc=vals[0],ap=vals[1])
def main():
 data={}
 for tag,bench in zip(TAGS,[(.665192213321507,.5429069975859617),(.8253064796444759,.8427964556937804)]):
  scores=[]
  for seed in SEEDS:
   doc=rebuild(tag,seed);data[tag+'_'+str(seed)]=doc;scores.append([doc['auroc'],doc['ap']])
  mu=np.mean(scores,axis=0)
  print('reference',tag,mu,flush=True)
  np.testing.assert_allclose(mu,bench,atol=1.e-9,rtol=0)
 (OUT/'receipt.json').write_text(json.dumps(dict(data=data,code=sha(Path(__file__)),job=os.getenv('PBS_JOBID')),indent=1)+'\n')
if __name__=='__main__':main()
