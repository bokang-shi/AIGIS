"""Reuse the preserved references and repair the missing-geometry mask.

The old failed release, manifest and reports remain intact. The only model
difference in the new release is metadata normalization for unavailable
conformers. Reconstruct the exact old failure before rerunning all original
score and batch-independence assertions.
"""
from bench import *
import spatial_package18 as original
from spatial_package18 import r,n,a,w,build
import shutil,gc
OLD='58cc7aa50fda6fc5809d3a2c73e2a58062c064f4cfa45212ad2a7cbd203b3e18'
PREVIOUS='4d9b5e7d7e0092434978a73300d448183963dfce547487d169f3ae63c82c9122'
PACKAGER='064442967f56fae24ceb3a815cc3e7f3233a3daae7e82be45b3ac81121423e7e'
PATH=original.SERVICE
NEW=PATH.with_name('service_v2')
def pack():
 old=json.loads((REPORT/'spatial_package.json').read_text())
 file=PATH/'manifest.json'
 assert sha(file)==OLD==old['files']['manifest.json']
 assert old['code']==PACKAGER==sha(HERE/'spatial_package18.py')
 desc=json.loads(file.read_text());next_sources=original.sources()
 assert desc['source']['spatial_role18.py']==PREVIOUS
 assert {k for k,v in desc['source'].items()if next_sources[k]!=v}=={'spatial_role18.py'}
 assert desc['files']=={n:v for n,v in old['files'].items()if n!='manifest.json'}
 NEW.mkdir(exist_ok=True,parents=True)
 paths=[]
 for name,digest in desc['files'].items():
  src=PATH/name;dest=NEW/name
  assert name==Path(name).name and sha(src)==digest
  if not dest.exists():
   try:dest.hardlink_to(src)
   except OSError:
    # RDS filesystems may disallow cross-directory hard links.
    def copy(f):
     with src.open('rb')as h:shutil.copyfileobj(h,f,1024**2)
    atomic(dest,copy)
  assert sha(dest)==digest
  paths.append(dest)
 card=NEW/'manifest.json'
 updated=dict(desc,source=next_sources,previous=OLD,
   correction='Set physical metadata to zero whenever the training geometry cache had no valid conformer.')
 if card.is_file():assert json.loads(card.read_text())==updated
 else:jwrite(card,updated)
 return sha(card),paths+[card]
def explain():
 sample=RUN/'inputs/fixed/recognition_cases.npz'
 assert sha(sample)==original.CASE
 ex=read(sample,'rows','smiles','native')
 raw=build.build(ex['smiles'].tolist())
 data=read(a.MERGE,'context','physical','present','support')
 assert json.loads(a.TRACE.read_text())['files'][a.MERGE.name]==sha(a.MERGE)
 ids,x,q,y=original.native(0)
 ix=np.searchsorted(q,ex['rows']);np.testing.assert_array_equal(q[ix],ex['rows'])
 ids,fields=ids[ix],x[ix];np.testing.assert_array_equal(ids,ex['native'])
 physical=np.column_stack((raw['count'],raw['atoms'])).astype('f')
 corrected=r.physical_view(raw);present=raw['status']==1
 np.testing.assert_array_equal(present,data['present'][q[ix]])
 np.testing.assert_array_equal(corrected,data['physical'][q[ix],:2])
 np.testing.assert_array_equal(corrected[present],physical[present])
 assert (corrected[~present]==0).all()
 models=r.learned(read(NEW/'trees.npz'),0)
 old=dict(support=data['support'],physical=physical,present=present)
 new=dict(old,physical=corrected)
 expected=y['base'][ix,:72]
 def baseline(z):
  i,j,block=r.compute('base',ids,fields,z,None)
  out=np.zeros_like(expected)
  for col,task in enumerate(r.STEPS):out[i,j,col]=models['base',task].predict(block,raw_score=True,num_threads=THREADS)
  return out
 bad=baseline(old);good=baseline(new)
 np.testing.assert_array_equal(good,expected)
 diff=np.sum(bad!=expected,axis=(1,2));rows=np.flatnonzero(diff)
 assert diff.sum()==625 and rows.tolist()==[6,7,14]and np.all(~present[rows])
 log('reproduced old failure and restored parity',rows.tolist(),diff[rows].tolist(),float(np.max(abs(bad.astype('f')-expected))))
 return dict(previous=OLD,case=original.CASE,affected_rows=rows.tolist(),global_ids=ex['rows'][rows].tolist(),
   raw_atoms=raw['atoms'][rows].tolist(),status=raw['status'][rows].tolist(),previous_differences=diff.tolist(),
   old_mismatches=int(diff.sum()),corrected_differences=0,old_maximum=float(np.max(abs(bad.astype('f')-expected))))
def main():
 assert ON_CX3
 start=time.time()
 archive,items=pack();log('reused intact donor and performance models',archive)
 stats=explain();gc.collect()
 # The original numerical proof is unmodified and runs in full again.
 original.SERVICE=NEW
 original.verify(archive)
 check=REPORT/'spatial_service_check.json';z=json.loads(check.read_text())
 assert z['files_manifest']==archive and z['source']==PACKAGER and z['single_and_reversed_exact']
 assert len(z['verified'])==4 and sum(row['rows']for row in z['verified'])==N
 assert not any(row['head_mismatches']for row in z['verified'])
 done('spatial_repaired',items+[check],original=sha(REPORT/'spatial_package.json'),source=sha(Path(__file__)),
    seconds=time.time()-start,status=stats,proof=z['verified'],query_outcomes=0)
 log('serving repaired',archive,round(time.time()-start,2))
if __name__=='__main__':main()

