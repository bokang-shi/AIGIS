"""Compute previously uncached human ESM means using the exact Phase XII kernels and frozen local weights."""
from core import *
import re,ast,math,time
weights=A/'phase11/2026-12-12/pursuit/esm650/weights'
layers=(16,24,33);D=1280;DEV='cuda'
def dev(a,dtype=None):
 return torch.as_tensor(a,dtype=dtype,device=DEV)
src=ROOT/'architecture_optimisation/phase12_2026-12-15/human_embed.py'
def previous_functions():
 # Reuse only the two unlabelled routines. The Phase XII training environment and data modules are never imported.
 assert sha(src)==json.loads((Z/'registry.json').read_bytes())['inputs'][label(src)]['sha256']
 tree=ast.parse(src.read_text('utf-8'))
 keep=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('model_setup','iterate')]
 assert len(keep)==2
 env=globals().copy()
 exec(compile(ast.Module(body=keep,type_ignores=[]),str(src),'exec'),env)
 return env['model_setup'],env['iterate']
def main():
 global torch
 import torch,transformers
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.is_available()
 model_setup,iterate=previous_functions()
 F=Z/'full';F.mkdir(exist_ok=True)
 h=Z/'uniprot/human.tsv.gz'
 v=load_axis();refs=list(v['acc']);sup=read(Z/'supplements.npz')
 rows={r['Entry']:r for r in tsv(h)}
 assert len(rows)==20429 and set(refs)<=rows.keys()
 allids=refs+sorted(rows.keys()-set(refs))
 seq=[r['Sequence']for r in map(rows.__getitem__,allids)]
 hashes=[digest(s)for s in seq]
 assert np.array_equal(hashes[:len(refs)],v['seq_sha256'])
 out=np.empty((len(allids),3,1280),np.float16)
 out[:len(refs)]=np.load(Z/'esm.npy',mmap_mode='r')
 known={k:i for i,k in enumerate(sup['acc'])}
 missing=[];extra_cached=[]
 for i in range(len(refs),len(allids)):
  k=allids[i]
  if k in known:
   j=known[k];assert sup['seq_sha256'][j]==hashes[i] and sup['reviewed'][j]
   out[i]=sup['mean'][j];extra_cached.append(i)
  else:missing.append(i)
 assert len(extra_cached)==2 and len(missing)==100
 # Cover short and long reference proteins to detect extraction drift, without using phenotype labels.
 check=np.argsort(v['length'],kind='stable')[[131,1230,3200,10001,15000,17600,19250,19900,20200]].tolist()
 seq=[re.sub('[^ACDEFGHIKLMNPQRSTVWY]','X',s)for s in seq]
 print('new',len(missing),'residues',sum(len(seq[i])for i in missing),'max',max(len(seq[i])for i in missing),'controls',len(check),'weights',weights,flush=True)
 timer=time.time()
 tok,model=model_setup();seen=set();controls=[];values=[]
 with torch.no_grad():
  for j,hidden in iterate(check+missing,seq,tok,model):
   assert j not in seen;seen.add(j)
   mean=hidden.mean(0).half().cpu().numpy()
   assert mean.shape==(3,1280)and np.isfinite(mean).all()and np.all(np.linalg.norm(mean.astype('f'),axis=1)>0)
   if j in check:
    x=out[j].astype('d');y=mean.astype('d')
    cos=(x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
    controls.append(dict(acc=allids[j],length=len(seq[j]),cosine16=cos[0],cosine24=cos[1],cosine33=cos[2],rmse=float(np.sqrt(np.mean((x-y)**2)))))
    values.append(cos)
   else:out[j]=mean
   if len(seen)%25==0:print('computed',len(seen),time.time()-timer,flush=True)
 assert seen==set(missing+check)
 table(F/'esm_replay.tsv',controls)
 print('control cosine min',np.min(values,axis=0),'peak GB',torch.cuda.max_memory_allocated()/1e9)
 assert np.min(values)>.999
 assert np.array_equal(out[:len(refs)],np.load(Z/'esm.npy',mmap_mode='r'))
 npy(F/'esm.npy',out)
 npz(F/'esm_new.npz',acc=np.array([allids[i]for i in missing]),seq_sha256=np.array([hashes[i]for i in missing]),row=np.asarray(missing,dtype='i4'),mean=out[missing])
 final('full/esm',[W/'full_esm.py'],[src,Z/'axis.npz',Z/'esm.npy',Z/'supplements.npz',Z/'uniprot/human.tsv.gz',weights/'snapshot.json'],[F/'esm.npy',F/'esm_new.npz',F/'esm_replay.tsv'],axis_sha256=digest('\n'.join(allids)+'\n'),n_rows=len(out),n_recomputed=len(missing),n_reused=len(out)-len(missing),settings=json.loads((Z/'registry.json').read_bytes())['esm'],min_replay_cosine=np.min(values,axis=0).tolist(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,peak_vram_bytes=torch.cuda.max_memory_allocated(),elapsed=time.time()-timer)
if __name__=='__main__':main()
