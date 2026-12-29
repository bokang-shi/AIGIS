"""Train peer-retrieval models; score only after freezing projectors.

The dictionary was fitted to historical structures with no labels. This
training program sees only the common historical motifs and registered C/P23
project pairs. No benchmark targets are loaded into this process.
"""
from bench import *
import project_panel18 as source
import project_model18 as model
import project_search18 as search
from motif_dictionary18 import verified
from motif_features18 import H,TOTAL,FIELDS,ROLE
from motif_learn18 import signature,save,restore
from series_paths18 import digest,compressed
import gc,math,torch
def locations(name):
 assert name in source.MODES
 return source.STORAGE/name,source.OUTPUT/f'nearest_{name}.npz',REPORT/f'project_fit_{name}.json'
def inputs(device):
 data,receipt=source.verified()
 banks=[];sizes=[];cards=[];status=None;lexicon=None
 for j in range(4):
  table0,vocabulary,pin,proof=verified(j)
  if status is None:status=table0['status'].copy();lexicon=proof
  assert np.array_equal(status,table0['status'])and proof==lexicon
  assert np.all(status>0.)
  banks.append(model.m.SparseBags(table0,device))
  sizes.append(len(vocabulary['value']));cards.append(pin)
  log('registered channel',FIELDS[j],sizes[-1])
  del table0,vocabulary;gc.collect()
 assert np.all(status[data['mol']]>0)
 assert tuple(FIELDS)==model.m.TOKENS
 return data,banks,sizes,receipt,cards
def optimize(name,spec,data,receipt,banks,net,device,path,epochs=model.EPOCHS,batch=model.BATCH,save_at=model.SAVE,per=source.PER_SOURCE):
 key=signature(spec)
 cross=name=='scaffold';swap=name=='reassigned'
 optim=model.m.optimizer(net,spec['sparse_updates'])
 pool=source.blocks(data,cross)
 start=0;files={};history=[]
 latest=path/'resume.pt';state=path/'resume.json'
 if latest.is_file()and state.is_file():
  card=json.loads(state.read_text())
  if card['hash']==sha(latest):
   current=restore(latest,card['hash'],device)
   assert current['key']==key and current['epoch']==card['epoch']
   start=card['epoch'];history=current['history'];files=current['weights']
   net.load_state_dict(current['model'])
   for op,saved in zip(optim,current['optimizer'],strict=True):op.load_state_dict(saved)
   for f,pin in files.items():assert sha(path/f)==pin
   del current;gc.collect()
   log('resuming document retrieval',name,start)
 batches=2*per//batch
 assert batches*batch==per*2
 for epoch in range(start,epochs):
  begin=time.time()
  torch.manual_seed(model.SEED+epoch*47031)
  pairs,stats=source.generate(data,pool,epoch,per)
  if epoch==0:assert stats==receipt['blocks'][str(cross)]
  ligands=data['mol'][pairs];docs=data['doc_of'][pairs[:,:,0]]
  assert ligands.max()<H and np.all(docs[:,0]!=docs[:,1])
  net.train()
  trace=torch.zeros(9,dtype=torch.float64,device=device)
  for i in range(batches):
   sl=slice(i*batch,(i+1)*batch)
   norm=(epoch*batches+i)/(epochs*batches)
   update=model.step(net,banks,ligands[sl],docs[sl],optim,norm,swap,spec['amp'])
   trace+=update.double()
   if epoch==start and i in (0,63):
    step=update.cpu().numpy();assert np.isfinite(step).all()
    log('document retrieval initialization',name,i+1,batches,np.round(step,5).tolist(),round(time.time()-begin,2))
  mean=trace.cpu().numpy()/batches
  assert np.isfinite(mean).all()
  record=dict(epoch=epoch+1,trace=mean.tolist(),seconds=time.time()-begin,**stats)
  history.append(record)
  log('historical contrast',name,epoch+1,epochs,np.round(mean,5).tolist(),round(time.time()-begin,2))
  if epoch+1 in save_at:
   f=path/f'project_{epoch+1:02d}.pt'
   files[f.name]=save(f,dict(model=net.state_dict(),epoch=epoch+1,key=key))
  if (epoch+1)%4==0 or epoch+1==epochs:
   pin=save(latest,dict(key=key,model=net.state_dict(),optimizer=[x.state_dict()for x in optim],
      history=history,weights=files,epoch=epoch+1))
   jwrite(state,dict(key=key,hash=pin,epoch=epoch+1,history=history,weights=files))
 assert len(history)==epochs and len(files)==len(save_at)
 return dict(weights=files,trace=history)
@torch.inference_mode()
def infer(net,banks,roster,batch=2048):
 net.eval();z=np.empty((len(roster),model.SIZE),'f')
 for i in range(0,len(roster),batch):
  sl=slice(i,min(len(roster),i+batch))
  z[sl]=model.represent(net,banks,roster[sl]).cpu().numpy()
 assert np.isfinite(z).all()
 norms=np.sqrt(np.einsum('ij,ij->i',z,z));np.testing.assert_allclose(norms,1.,atol=.00002)
 check=np.array([len(z)-1,0,1,0,63,len(z)-2])
 compare=model.represent(net,banks,roster[check]).cpu().numpy()
 single=model.represent(net,banks,roster[check[:1]]).cpu().numpy()
 delta=float(np.max(abs(compare-z[check])))
 one=float(np.max(abs(single-z[check[:1]])))
 assert max(delta,one)<.00005
 return z,dict(repeat=delta,single=one,norm=float(np.max(abs(1.-norms))))
def diagnostic(data,train,query,ids):
 assert np.intersect1d(train,query).size==0
 assert np.all(~data['hold'][ids])and np.all(data['hold'][query])
 paper=data['doc_of'];doc=paper[query]
 assert doc.min()>=0
 # The historical task is to recover an eligible single-paper peer. Only
 # a single-paper identity can serve as a retrieval document here.
 valid=np.isin(doc,paper[train])
 match=paper[ids]==doc[:,None]
 details=[]
 for tag,take in [('all',np.ones(len(query),bool)),('C',doc<19053),('P23',doc>=19053)]:
  ok=take&valid
  if not np.any(ok):continue
  result=dict(subset=tag,total=int(take.sum()),possible=int(ok.sum()),documents=len(np.unique(doc[ok])))
  for k in (1,5,10,32):
   success=match[ok,:k].any(1)
   _,ix,count=np.unique(doc[ok],return_inverse=True,return_counts=True)
   result['hit'+str(k)]=success.mean()
   result['macro'+str(k)]=np.mean(np.bincount(ix.ravel(),weights=success)/count)
  details.append(result)
 return details,valid,match
def run(slot,cpu=False):
 assert ON_CX3 and 0<=slot<len(source.MODES)
 name=source.MODES[slot]
 begin=time.time();torch.set_num_threads(THREADS)
 if not cpu:
  assert torch.cuda.is_available()
  torch.backends.cuda.matmul.allow_tf32=False
 dev=torch.device('cpu'if cpu else'cuda')
 data,banks,sizes,receipt,cards=inputs(dev)
 spec=dict(code=sha(Path(__file__)),model=sha(HERE/'project_model18.py'),base=sha(HERE/'motif_model18.py'),search=sha(HERE/'project_search18.py'),
   name=name,role=ROLE,host=str(dev),roster=sha(source.NOTE),epochs=model.EPOCHS,seed=model.SEED,batch=model.BATCH,
   width=model.SIZE,temperature=model.TEMPERATURE,blocks=2*source.PER_SOURCE,labels=0,dictionaries=cards,vocabulary=sizes,
   torch=str(torch.__version__),sparse_updates=cpu,amp=not cpu and torch.cuda.is_bf16_supported(),neighbors=search.WIDTH)
 root,packet,proof=locations(name);key=signature(spec);path=root/key[:20];path.mkdir(parents=True,exist_ok=True)
 net=model.encoder(sizes,cpu=cpu).to(dev)
 log('historical study retrieval ready',name,dev,sizes,round(time.time()-begin,1))
 training=optimize(name,spec,data,receipt,banks,net,dev,path)
 gc.collect()
 if not cpu:torch.cuda.empty_cache()
 f=f'project_{model.EPOCHS:02d}.pt'
 sealed=restore(path/f,training['weights'][f],dev);assert sealed['key']==key and sealed['epoch']==model.EPOCHS
 net.load_state_dict(sealed['model'])
 del sealed;gc.collect()
 # The final encoder is fixed before scoring any historical probe or
 # original later query. No epoch is chosen from a probe or query metric.
 roster=np.r_[data['mol'],np.arange(H,TOTAL)].astype('i4')
 assert np.unique(roster).size==len(roster)
 z,parity=infer(net,banks,roster)
 hist,query=z[:source.N_ID],z[source.N_ID:]
 assert len(query)==N
 stage=time.time()
 bank0=np.flatnonzero(data['multiplicity']>0)
 ids,val=search.identify(hist,bank0,query,dev)
 log('original analogue search',name,ids.shape,round(time.time()-stage,2))
 check=np.array([N-1,0,4,1,0])
 sample,y=search.identify(hist,bank0,query[check],dev)
 np.testing.assert_array_equal(sample,ids[check])
 np.testing.assert_allclose(y,val[check],atol=2.e-6)
 # Diagnostic includes only single-paper discovery identities, never a
 # training document alias which recurs among the held probe structures.
 train=np.flatnonzero((data['doc_of']>=0)&~data['hold'])
 held=np.flatnonzero(data['hold'])
 nearest,sim=search.identify(hist,train,hist[held],dev,depth=search.PROBE)
 probe,valid,match=diagnostic(data,train,held,nearest)
 compressed(packet,ids=ids,similarity=val,history=held.astype('i4'),available=valid,matched=match,
     doc=data['doc_of'][held],probe_peers=nearest,probe_scores=sim)
 done(proof.stem,[packet],signature=key,configuration=spec,training=training,parity=parity,diagnostic=probe,
   eligible_history=len(bank0),elapsed=time.time()-begin,gpu_bytes=0 if cpu else torch.cuda.max_memory_allocated())
 log('registered original neighbours',name,probe,round(time.time()-begin,2))
def fixture():
 assert not ON_CX3
 import tempfile
 torch.set_num_threads(1)
 model.fixture();search.fixture()
 dev=torch.device('cpu');rng=np.random.default_rng(59301)
 n=512
 card=dict(mol=np.arange(n,dtype='i4'),doc_of=np.repeat(np.arange(64,dtype='i4'),8),
  identity=np.arange(n,dtype='i4'),target=np.full(n,912,dtype='i2'),sign=np.ones(n,'i1'),
  endpoint=np.zeros(n,'i1'),hold=np.arange(n)%8==0,scaffold=np.arange(n))
 card['doc_of'][n//2:]+=19053
 card['doc']=card['doc_of'].copy()
 size=100
 bank0=dict(ptr=np.arange(n+1,dtype='i4')*8,index=rng.integers(size,size=(n*8,),dtype='i4'),weight=np.full(n*8,.3535,'f2'))
 banks=[model.m.SparseBags(bank0,dev)for _ in range(4)]
 source.OUTPUT.mkdir(parents=True,exist_ok=True)
 opts=dict(sparse_updates=True,amp=False)
 registered={}
 for cross in (False,True):
  p,registered[str(cross)]=source.generate(card,source.blocks(card,cross),0,64)
 for name in source.MODES:
  net=model.encoder([size]*4,cpu=True)
  with tempfile.TemporaryDirectory(dir=source.OUTPUT)as trial:
   args=(name,opts,card,dict(blocks=registered),banks,net,dev,Path(trial),2,32,(1,2),64)
   full=optimize(*args)
   again=optimize(*args);assert full==again
   x,_=infer(net,banks,np.arange(n),128)
   ref=np.flatnonzero(~card['hold']);q=np.flatnonzero(card['hold'])
   ids,v=search.identify(x,ref,x[q],dev,depth=32)
   analysis,valid,m=diagnostic(card,ref,q,ids)
   assert valid.all()and m.shape==(len(q),32)and len(analysis)==3
 print('all project arms, checkpoint recovery, chemical exclusion and study retrieval checks passed')
if __name__=='__main__':fixture()if '--fixture'in sys.argv else run(SLOT-1,'--cpu'in sys.argv)
