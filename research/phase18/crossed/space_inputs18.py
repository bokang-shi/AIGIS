"""Export training molecules only. Validate every row manually against protected prefixes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from paths18 import *
import split18 as split
OUT=R/'crossed/space'
RAW=R.parent/'phase13_2026-12-18/competition/external/drugban/datasets'
def make(tag):
 assert LOCAL and tag in split.TAGS
 inc=RAW/tag/'cluster/source_train.csv'
 with inc.open('r',encoding='utf8',newline='')as f:rows=list(csv.DictReader(f))
 z,h=split.inputs(tag,split.SEEDS[0],True)
 s={};t={}
 assert len(z['y'])==len(rows)
 for j,line in enumerate(rows):
  i=s.setdefault(line['SMILES'],len(s))
  p=t.setdefault(line['Protein'],len(t))
  assert z['drug'][j]==i and z['t'][j]==p and z['dc'][j]==int(line['drug_cluster'])and z['tc'][j]==int(line['target_cluster'])
  assert z['y'][j]==int(float(line['Y']))
 assert np.array_equal(np.unique(z['drug']),np.arange(len(s)))and np.array_equal(np.unique(z['t']),np.arange(len(t)))
 assert read(split.HOME/(tag+'.npz'),'valid')['valid'].all()and len(s)==len(z['bits']) and len(t)==len(z['esm'])
 p=OUT/(tag+'.npz')
 inputs=dict(sm=np.asarray(list(s)),digests=np.asarray([hashlib.sha256(x.tobytes()).hexdigest() for x in z['bits']],dtype='S64'))
 if p.exists():
  old=read(p)
  for k in inputs:assert np.array_equal(old[k],inputs[k])
 else:
  f=tmp(p)
  with f.open('wb')as handle:np.savez_compressed(handle,**inputs)
  f.replace(p)
 return dict(archive=sha(p),prefix=h,data=sha(inc),records=len(rows),n=len(s),protein=len(t))
if __name__=='__main__':
 proof={k:make(k)for k in split.TAGS}
 assert sum(x['n']for x in proof.values())==10017
 proof.update(code=sha(Path(__file__)),protocol=sha(split.ROOT/'SPACE_PLAN.md'))
 f=split.ROOT/'space_inputs18.json'
 if f.exists():assert load(f)==proof
 else:write(f,proof)
 stamp('verified',proof)
