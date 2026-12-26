"""Assemble a fold-specific, deployable donor-only reference matrix."""
from bench import *
import position_memory18 as m
from series_paths18 import digest
import gc
FOLDER=RUN/'inputs/fixed'if ON_CX3 else OUT
DATA=Path(os.environ['WORK'])/'phase17/input'if ON_CX3 else G
REF=DATA/'development.npz'
NETWORK=DATA/'views_6523.pt'if ON_CX3 else R16/'correspond/all/views_6523/final.pt'
CHEM=(FOLDER if ON_CX3 else B/'series')/'series_original.npz'
MAPPING=BANK/'bank_later.npz'
BANK_PIN='68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73'
QUERY_PIN='53ec1b207b6bfb2b36a02c5bc8b576759719dbe1a79217fd91bb452c2166793e'
def directory(k):return MODELS/'position'/f'fold{k}'
def smiles(ix):
 assert sha(CHEM)==QUERY_PIN
 v=read(CHEM,'smiles_bytes','smiles_offset')
 raw=v['smiles_bytes'].tobytes();offset=v['smiles_offset']
 assert len(offset)==N+1 and offset[-1]==len(raw)and np.all(np.diff(offset)>0)
 return [raw[offset[p]:offset[p+1]].decode('utf8')for p in ix]
def assemble(k):
 assert ON_CX3 and 0<=k<4
 start=time.time();root=directory(k)
 manifest=m.definitions(FOLDER)
 assert sha(NETWORK)==manifest['inputs']['weights']and sha(REF)==manifest['inputs']['reference']
 assert sha(MAPPING)==BANK_PIN
 data=read(REF,'packed','graph','language','fold','group','eligible')
 index=read(MAPPING,'fold','groups','ok')
 for f,a in [('fold','fold'),('groups','group'),('ok','eligible')]:np.testing.assert_array_equal(index[f],data[a])
 selected=np.flatnonzero(index['fold']!=k);excluded=np.flatnonzero(index['fold']==k)
 allowed=index['fold']!=k
 assert len(selected)+len(excluded)==N and not np.intersect1d(data['group'][selected],data['group'][excluded]).size
 assert not set(map(bytes,data['packed'][selected,0])).intersection(map(bytes,data['packed'][excluded,0]))
 lookup=np.full(N,-1,'i4');lookup[selected]=np.arange(len(selected))
 payload=dict(fold=data['fold'][selected],group=data['group'][selected],eligible=data['eligible'],index=selected,
    screen=data['packed'][selected,0])
 counts={}
 for key,label in [('pos','active'),('neg','weak')]:
  row=read(MAPPING,key)[key]
  row=row[allowed[row//TGT]]
  q,t=np.divmod(row,TGT);h=lookup[q]
  assert h.min()>=0 and np.all(index['ok'][t])and not np.any(index['fold'][q]==k)
  matrix=m.sparse.csr_matrix((np.ones(len(t),'f'),(h,t)),shape=(len(selected),TGT))
  assert np.all(matrix.data==1.)
  counts[label]=int(matrix.nnz)
  m.encode_csr(payload,label,matrix)
 assert m.decode(payload,'active').multiply(m.decode(payload,'weak')).nnz==0
 log('isolated training-only groups',k,len(selected),counts)
 news=m.postings(FOLDER,manifest)
 texts=smiles(selected)
 terms=m.chemistry(texts,data['packed'][selected],news)
 assert all(tag['known'].all()for tag in terms.values())
 for tag,table in m.evidence(terms,news).items():m.encode_csr(payload,tag,table)
 del news,terms,texts;gc.collect()
 log('constructed historical postings',k,round(time.time()-start,2))
 m.torch.set_num_threads(THREADS);model=m.network(NETWORK,'cpu')
 dense=m.encode(model,data['packed'][selected],data['graph'][selected],data['language'][selected])
 for field,value in dense.items():payload[field]=value.detach().numpy()
 del model,data;gc.collect()
 f=root/'donors.npz';put(f,**payload)
 with np.load(f,allow_pickle=False)as z:
  for name,v in payload.items():np.testing.assert_array_equal(v,z[name])
 note=root/'memory.json'
 cfg=dict(scope='original_only',code=sha(Path(m.__file__)),worker=sha(Path(__file__)),columns=m.CODES,weights=m.WEIGHTS,fold=k,
       n=len(selected),held_rows=0,held_fold=k,groups=int(len(np.unique(payload['group']))),roster=digest(selected),
       donor_labels=counts,files={f.name:sha(f)},inputs=manifest['inputs'],columns_by_view={v:int(x.shape[1])for v,x in dense.items()},
       bank=BANK_PIN,chemistry=QUERY_PIN)
 jwrite(note,cfg)
 done('position_assemble_'+str(k),[note,f],configuration=cfg,bytes=f.stat().st_size,seconds=time.time()-start)
 log('verified donor matrix',sha(note),round(time.time()-start,2))
if __name__=='__main__':assemble(SLOT-1)
