"""Self-checkpointing training shards for recording and response likelihoods.

Compact, source-pinned model archives are persistent. Full development score
slabs are regenerable from those archives and remain in scratch. Only the
approved query fingerprints are read during fitting and inference.
"""
from bench import *
from series_paths18 import digest
import assignment_cases18 as c
from assignment_cases18 import a,p,MODEL,DIR,CACHE
import assignment_model18 as m
from threadpoolctl import threadpool_limits
import gc,zipfile
PARTS=c.PARTS;BLOCK=12
def receipt(slot):return REPORT/f'assignment_fit_{slot}.json'
def result(slot):return CACHE/f'forecast_{slot}.npy'
def index_file(slot):return MODEL/f'index_{slot}.json'
def material(cfg,x):
 assert sha(p.MOLECULES)==p.PINS[p.MOLECULES.name]
 rows,_,ref=a.search.register()
 d=np.ascontiguousarray(ref[rows[x['gallery']]])
 query=read(p.MOLECULES,'fp')['fp']
 assert d.shape==(447419,5,256)and digest(d)==cfg['chemistry']and query.shape==(N,5,256)
 return d,query
def marginal(d):
 counts=np.zeros(m.VIEWS*m.BITS,'i8')
 for i in range(0,len(d),4096):
  counts+=m.full(d[i:i+4096]).sum(0,dtype='i8')
 return counts.astype('f8')/len(d)
def layout(x,slot):
 ii=np.flatnonzero(x['slots']==slot)
 assert np.all(x['count'][ii]>0)and np.all(x['eligible'][ii])
 p0=np.r_[0,np.cumsum(x['count'])]
 c0=np.r_[0,np.cumsum(x['degree_controls'])]
 return [(int(t),slice(p0[t],p0[t+1]),slice(c0[t],c0[t+1]))for t in ii]
def task(item,data,d,query,prior,audit):
 t,rows,idx=item
 pos=data['case'][rows];bg=data['random'][idx];hard=data['hard'][idx]
 assert np.all(data['target'][rows]==t)and np.unique(pos).size==len(pos)>0
 assert np.intersect1d(pos,bg).size==0 and np.intersect1d(pos,hard).size==0
 assert np.array_equal(data['stratum'][bg],data['stratum'][hard])
 assert len(np.unique(bg))==len(np.unique(hard))==len(hard)
 sign=data['sign'][rows]
 heads=m.fit(m.full(d[pos]),d[bg],d[hard],sign,data['paper_weight'][rows],prior,t)
 saved=m.save(heads)
 scores=m.predict(query,heads)
 discrepancy=m.validate(heads,query,scores,saved)if audit else None
 diagnostics=dict(target=t,reported=len(pos),active=int((sign==1).sum()),weak=int((sign==0).sum()),
   alternatives=len(hard),coordinates=digest(heads[0]),model=hashlib.sha256(saved).hexdigest(),
   audit=discrepancy,bytes=len(saved),scores=digest(scores),boosters=[int(b.num_trees())if b is not None else 0 for b in heads[2]])
 return scores,saved,diagnostics
def train_block(data,d,query,prior,items):
 scores=[];info=[]
 stream=io.BytesIO()
 with zipfile.ZipFile(stream,'w')as z:
  for j,item in enumerate(items):
   y,packet,summary=task(item,data,d,query,prior,j==0)
   scores.append(y);info.append(summary)
   z.writestr(zipfile.ZipInfo(str(item[0])+'.zip'),packet)
 return np.stack(scores,axis=1),stream.getvalue(),info
def reload_block(model,query,notes):
 scores=[]
 with zipfile.ZipFile(model)as z:
  for meta in notes:
   blob=z.read(str(meta['target'])+'.zip')
   assert hashlib.sha256(blob).hexdigest()==meta['model']
   model=m.restore(blob);result=m.predict(query,model)
   assert digest(result)==meta['scores']
   scores.append(result)
 return np.stack(scores,axis=1)
def calculate(slot):
 assert ON_CX3 and 0<=slot<PARTS
 started=time.time()
 data,spec=c.verified()
 layout0=layout(data,slot);targets=[k[0]for k in layout0]
 d,raw=material(spec,data);query=m.full(raw)
 prior=marginal(d)
 cfg=dict(source=sha(Path(__file__)),model=sha(HERE/'assignment_model18.py'),roles=m.TASKS,features=m.FEATURES,
   labels=0,scope=p.ROLE,cases=sha(c.NOTE),schema=spec['chemistry'],samples=spec['gallery'],tasks=PARTS,
   queries=digest(raw),global_marginals=digest(prior),slot=slot,targets=targets,threads=THREADS,
   processor=m.lgb.__version__,block=BLOCK)
 key=a.signature(cfg);prefix=str(slot)+'_'+key[:20]
 records=MODEL/'heads'/prefix;records.mkdir(exist_ok=True,parents=True)
 temporary=CACHE/'scores'/prefix;temporary.mkdir(exist_ok=True,parents=True)
 shape=(N,len(targets),len(m.FEATURES))
 dest=result(slot);tmp=dest.with_suffix('.part.npy')
 out=np.lib.format.open_memmap(tmp,'w+',dtype='f',shape=shape)
 summary=[];backups={};completed=0
 for first in range(0,len(targets),BLOCK):
  names=targets[first:first+BLOCK];items=layout0[first:first+BLOCK]
  base=f'chunk_{first:04d}';file=temporary/(base+'.npy');archive=records/(base+'.zip');note=records/(base+'.json')
  rec=json.loads(note.read_text())if note.is_file()else {}
  stamp=dict(targets=names,key=key)
  resumed=False
  if rec.get('stamp')==stamp and archive.is_file()and sha(archive)==rec['archive']:
   notes=rec['diagnostics']
   if file.is_file()and sha(file)==rec['output']:
    y=np.load(file)
   else:
    y=reload_block(archive,query,notes)
    atomic(file,lambda f:np.save(f,y))
    assert sha(file)==rec['output']
   resumed=True
  else:
   y,packet,notes=train_block(data,d,query,prior,items)
   atomic(file,lambda f:np.save(f,y));atomic(archive,lambda f:f.write(packet))
   assert sha(archive)==hashlib.sha256(packet).hexdigest()
   if first==0:np.testing.assert_array_equal(reload_block(archive,query,notes),y)
   jwrite(note,dict(stamp=stamp,archive=sha(archive),output=sha(file),diagnostics=notes))
  assert [meta['target']for meta in notes]==names
  assert y.shape==(N,len(names),len(m.FEATURES))and np.isfinite(y).all()
  assert all(digest(y[:,i])==desc['scores']for i,desc in enumerate(notes))
  out[:,first:first+len(items)]=y;summary+=notes
  completed+=len(items)
  backups[base]=dict(archive=sha(archive),information=sha(note))
  log('trained assignment',slot,completed,len(targets),'resumed'if resumed else'fit',sum(v['reported']for v in notes),round(time.time()-started,1))
  gc.collect()
 out.flush();del out
 tmp.replace(dest)
 jwrite(index_file(slot),dict(configuration=cfg,signature=key,records=backups,bank=prefix,diagnostics=summary))
 checked=[v['audit']for v in summary if v['audit']is not None]
 assert len(checked)==len(backups)
 stats=dict(receptors=len(targets),exposures=sum(v['reported']for v in summary),
   alternatives=sum(v['alternatives']for v in summary),storage=sum(v['bytes']for v in summary),
   booster_count=np.count_nonzero([v['boosters']for v in summary],axis=0).tolist(),
   archived_replays=len(checked),max_error=max(checked),output=shape)
 done(receipt(slot).stem,[dest,index_file(slot)],configuration=cfg,signature=key,summary=stats,seconds=time.time()-started)
 log('saved and verified assignment',slot,stats)
if __name__=='__main__':
 with threadpool_limits(limits=1,user_api='blas'):calculate(SLOT-1)
