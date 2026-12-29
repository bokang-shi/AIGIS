"""Run independent shards from one PBS allocation with a fixed thread and memory budget."""
import os,sys,time,subprocess,json,hashlib,concurrent.futures
from pathlib import Path
ROOT=Path(os.environ['SRC'])
RUN=Path(os.environ['XXII'])
LOG=RUN/'logs'/'slots'/os.environ['UNIT']/os.environ['PBS_JOBID']
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dispatch():
 started=time.time()
 count,workers,threads=map(int,sys.argv[1:4])
 assert 1<=workers<=count<=100 and threads>=1 and workers*threads==int(os.environ['THREADS'])
 assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
 app=(ROOT/sys.argv[4]).resolve()
 assert app.is_file() and app.is_relative_to(ROOT.resolve()) and app.suffix=='.py'
 LOG.mkdir(parents=True,exist_ok=True)
 def run(slot):
  iso=Path(os.environ['TMPDIR'])/str(slot);iso.mkdir(exist_ok=True)
  env=dict(os.environ,THREADS=str(threads),SLOT=str(slot),OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),
    OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',BLIS_NUM_THREADS='1',OMP_WAIT_POLICY='passive',TMPDIR=str(iso))
  args=[v.replace('%SLOT%',str(slot))for v in sys.argv[5:]]
  f=LOG/f'{slot}.log'
  t=time.time()
  with f.open('w')as log:ret=subprocess.run([sys.executable,'-B',str(app),*args],env=env,stdout=log,stderr=subprocess.STDOUT)
  rec=dict(returncode=ret.returncode,slot=slot,seconds=round(time.time()-t,2),sha256=sha(f))
  print('SLOT',json.dumps(rec),flush=True)
  if ret.returncode:print(f.read_text(errors='replace')[-1400:],flush=True)
  return rec
 with concurrent.futures.ThreadPoolExecutor(max_workers=workers)as pool:
  rows=list(pool.map(run,range(1,count+1)))
 receipt=dict(program=sys.argv[4],release=os.environ['REL'],script_sha=sha(app),slot_threads=threads,worker_slots=workers,shards=rows,
  job=os.environ['PBS_JOBID'],seconds=round(time.time()-started,3))
 card=LOG/'run.json';card.write_text(json.dumps(receipt,indent=1,sort_keys=True)+'\n')
 assert all(x['returncode']==0 for x in rows)
 print('CHILDREN',str(LOG.relative_to(RUN)),sha(card),receipt['seconds'],flush=True)
if __name__=='__main__':dispatch()
