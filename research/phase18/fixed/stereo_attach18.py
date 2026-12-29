"""Matched, subset-aware transfer of the three graph field experiments."""
from bench import *
from series_paths18 import compressed,digest
from alias_projection18 import FILE,PINS
import stereo_train18 as field
from motif_attach18 import describe,VARS,native
import gc,subprocess
DIR=field.DEST;MODEL=field.STORE;CACHE=field.TEMPORARY
MODELS0=field.TREATMENTS
NATIVE=99;EXTRA=24;SIZE=NATIVE+EXTRA
SUPP=DIR/'supplement.npz';RAW=DIR/'raw.npz';LOG=REPORT/'stereo_attach.json'
MATRIX=CACHE/'addresses.npy'
def model(name):
 home,matrix,out,receipt=field.paths(name)
 r=json.loads(receipt.read_text());cfg=r['configuration']
 assert field.signature(cfg)==r['signature']and cfg['scope']=='original_only'and cfg['name']==name
 assert cfg['labels_used']==0 and cfg['historical_aliases']==440335 and cfg['n']==field.NQUERY
 assert cfg['code']=={k:sha(HERE/(k+'.py'))for k in field.CODE}
 assert cfg['heads']==list(field.TASKS)and cfg['ranking']==list(field.TRIALS)
 assert cfg['epochs']==field.model.EPOCHS and tuple(cfg['saves'])==field.model.SAVE
 assert len(r['snapshots'])==len(r['parity'])==len(cfg['saves'])
 for f in r['parity']:
  assert max(f['single'],f['batched'],f['atom_order'])<.0004
 for f,h in r['snapshots'].items():assert h==sha(home/r['signature'][:16]/f)
 assert len(r['trace'])==cfg['epochs']
 for ep,log0 in enumerate(r['trace']):
  assert log0['epoch']==ep+1 and log0['examples']==cfg['historical_aliases']and np.isfinite(log0['objectives']).all()
 assert sha(out)==r['files'][out.name]and sha(matrix)==r['matrix']
 v=read(out);x=np.load(matrix,mmap_mode='r')
 assert digest(v['axis'])==cfg['receptor']and digest(v['query'])==cfg['query']
 assert tuple(v['methods'])==field.TRIALS
 assert x.shape==(field.NQUERY,2117,6) and x.dtype==np.float32
 return x,v,r,sha(receipt)
def vote(order):
 indices=[field.TRIALS.index(k)for k in ('active','conditional','balanced')]
 sets=order[:,:,indices]
 n=len(order)
 weights=np.broadcast_to(2./(2.+np.arange(sets.shape[-1])),sets.shape)
 flat=(TGT*np.arange(n,dtype='i8')[:,None,None,None]+sets).ravel()
 s=np.bincount(flat,weights=weights.ravel(),minlength=TGT*n).reshape(n,TGT)
 choice=np.argsort(-np.round(s,10),axis=1,kind='stable')[:,:EXTRA]
 assert np.all(take(s,choice)>0)
 return choice.astype('i2')
def assemble(xs,raw,axis,prior,ids):
 addr=np.full(TGT,-1,'i4');addr[axis]=np.arange(len(axis))
 extra=vote(raw);coords=np.column_stack((ids,extra))
 mapped=addr[coords.clip(0)].clip(0)
 grid=np.stack([describe(m,mapped,prior,True)for m in xs],axis=2)
 grid[coords<0]=0.
 assert np.isfinite(grid).all()
 return extra,grid.astype('f2')
def attach():
 assert ON_CX3
 start=time.time()
 z=native()
 xs,items,records,pins=zip(*[model(k)for k in MODELS0])
 axis=items[0]['axis'];queries=items[0]['query'];prior=items[0]['prior']
 np.testing.assert_array_equal(axis,np.flatnonzero(z['eligible']))
 data,source=field.study.verify();assert source==records[0]['configuration']['sources'][0]
 np.testing.assert_array_equal(field.model.target.biases(data),prior)
 np.testing.assert_array_equal(data['valid'][field.NVALID:]-field.H,queries)
 expected=[source]+[sha(REPORT/f'stereo_pack_{k}.json')for k in range(field.PARTS)]
 for j,(x,v,rec)in enumerate(zip(xs,items,records,strict=True)):
  spec=rec['configuration']
  assert spec['sources']==expected
  assert all(spec[k]==records[0]['configuration'][k]for k in ('layers','node_width','seed','batch_sizes','buckets','amp','device'))
  assert [e['identity_schedule']for e in rec['trace']]==[e['identity_schedule']for e in records[0]['trace']]
  for k in ('axis','query','prior'):np.testing.assert_array_equal(v[k],items[0][k])
  sample=np.random.default_rng(2283).choice(len(queries),142,replace=False)
  np.testing.assert_array_equal(field.rankings(x[sample],axis),v['top'][sample])
  validate(v['top'].reshape(-1,24),z['eligible'])
 counts=np.zeros((TGT,2),'i4')
 for mark in (0,1):
  keep=(data['value'][:,3]>0)&(data['value'][:,2]==mark)
  counts[axis,1-mark]=np.bincount(data['index'][keep],minlength=len(axis))
 assert tuple(counts.sum(0))==(448004,236914)
 del data;gc.collect()
 present=np.zeros(N,bool);present[queries]=True
 extra=np.full((N,EXTRA),-1,'i2')
 raw=np.stack([v['top']for v in items],axis=1)
 shape=(N,SIZE,len(MODELS0),len(VARS))
 tmp=MATRIX.with_suffix('.tmp.npy')
 grid=np.lib.format.open_memmap(tmp,mode='w+',dtype='f2',shape=shape)
 for i in range(0,len(queries),144):
  sl=slice(i,i+144);q=queries[sl]
  offer,values=assemble([x[sl]for x in xs],raw[sl],axis,prior,z['packed'][q])
  extra[q]=offer;grid[q]=values
 grid[~present]=0.
 validate(extra,z['eligible'],pad=True)
 ix=np.array([3,28,len(queries)-1,4,3]);q=queries[ix]
 r,y=assemble([x[ix]for x in xs[::-1]],raw[ix,::-1],axis,prior,z['packed'][q])
 np.testing.assert_array_equal(extra[q],r);np.testing.assert_array_equal(grid[q,:,::-1],y)
 assert np.isfinite(grid).all()
 grid.flush();del grid;tmp.replace(MATRIX)
 compressed(SUPP,extra=extra,support=counts,present=present,prior=prior,axis=axis)
 compressed(RAW,query=queries,top=raw[...,:10],models=np.array(MODELS0),methods=np.array(field.TRIALS))
 cfg=dict(file=sha(Path(__file__)),models=list(pins),scope='original_only',labels=0,addresses=PINS[FILE.name],
    extra=EXTRA,order=MODELS0,matrix=sha(MATRIX),shape=shape,features=VARS,extractor=sha(HERE/'motif_attach18.py'))
 done(LOG.stem,[RAW,SUPP],configuration=cfg,seconds=time.time()-start)
 log('sealed structural evidence',len(queries),round(time.time()-start,2))
def measured():
 assert ON_CX3
 r=json.loads(LOG.read_text());cfg=r['configuration']
 assert cfg['file']==sha(Path(__file__))and cfg['labels']==0
 for f in (SUPP,RAW):assert r['files'][f.name]==sha(f)
 path=BANK/'bank_later.npz';a=read(path,'ok','pos','neg')
 keys=np.sort(np.r_[a['pos'],a['neg']]);assert len(keys)==31227 and np.diff(keys).min()>0
 q,t=np.divmod(keys,TGT);query=read(RAW,'query')['query']
 inside=np.isin(q,query);q=q[inside];t=t[inside];ix=np.searchsorted(query,q)
 target=np.flatnonzero(a['ok']);j=np.searchsorted(target,t)
 np.testing.assert_array_equal(target[j],t)
 out=[]
 for h,name in enumerate(MODELS0):
  x,v,_,pin=model(name)
  assert cfg['models'][h]==pin
  np.testing.assert_array_equal(v['query'][ix],q)
  out.append(x[ix,j])
 p=compressed(DIR/'analysis/measured_only.npz',q=q.astype('i4'),t=t.astype('i2'),values=np.stack(out,axis=1))
 done('stereo_measured',[p],parent=sha(LOG),read_only=True,bank=sha(path),total=len(q),outside=int((~inside).sum()))
def fixture():
 assert not ON_CX3
 z=native();n=27;k=2117
 axis=np.flatnonzero(z['eligible'])
 rng=np.random.default_rng(831)
 prior=rng.normal(size=(6,k)).astype('f')
 xs=[rng.normal(size=(n,k,6)).astype('f')for _ in MODELS0]
 raw=np.stack([field.rankings(x,axis)for x in xs],axis=1);ids=z['packed'][:n]
 r,y=assemble(xs,raw,axis,prior,ids)
 j=np.array([1,2,5,1,26])
 s,v=assemble([x[j]for x in xs[::-1]],raw[j,::-1],axis,prior,ids[j])
 np.testing.assert_array_equal(s,r[j]);np.testing.assert_array_equal(v,y[j,:,::-1])
 print('verified shared nominations and role tensor',y.shape)
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 elif '--attach'in sys.argv:attach()
 elif '--measured'in sys.argv:measured()
 else:
  for flag in ('--attach','--measured'):subprocess.run([sys.executable,'-Bu',str(Path(__file__)),flag],check=True)
