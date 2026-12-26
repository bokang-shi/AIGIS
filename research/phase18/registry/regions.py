"""Extract label-free contextual regions from frozen ESM-2 650M representations.

The first shard spans the entire observed length range. Atomic shard receipts allow
the remaining protein batches to restart without a second complete extraction.
"""
from core import *
from pathlib import Path
import full_esm as kernels
import re,time,argparse,math
F=Z/'full'
ART=F/'region_shards'
ART.mkdir(exist_ok=True)
SOURCES=[F/'axis.npz',F/'reviewed.fasta',F/'pfam_fragments.npz',F/'pfam.npz',F/'esm.npy',kernels.src,kernels.weights/'snapshot.json']
CODE=[W/'regions.py',W/'full_esm.py']
def process_key():
 b=json.dumps(files([W/'core.py',*CODE,*SOURCES]),sort_keys=True).encode()
 return hashlib.sha256(b).hexdigest()
def jobs(n):
 order=np.argsort(n,kind='stable')
 # Deliberately cover the 34,350-residue extreme and both short and ordinary sequences first.
 pilot=order[np.linspace(0,len(n)-1,129,dtype=int)]
 held=set(pilot)
 chunks=[pilot.tolist()]
 chunk=[];tokens=0
 for i in order:
  if i in held:continue
  t=n[i]
  if len(chunk)>=448 or tokens+t>159000:
   chunks.append(chunk);chunk=[];tokens=0
  chunk.append(int(i));tokens+=t
 if chunk:chunks.append(chunk)
 assert np.array_equal(np.sort([i for ids in chunks for i in ids]),np.arange(len(n)))
 return chunks
def segment(n,annotations):
 # Assign equal-width location intervals as a control. Two- or three-residue peptides have explicit empty slots.
 edges=np.arange(5)*n//4
 quarters=[(int(l),int(h))for l,h in zip(edges[:-1],edges[1:])]
 assert sum(h-l for l,h in quarters)==n
 active=np.zeros(n,bool);found=[]
 # Longest first, then prioritize a different Pfam entry, with at most 1/4 overlap per segment.
 for l,h,c in annotations:
  assert 0<=l<h<=n
  active[l:h]=True
 if annotations:
  selected=np.zeros(n,bool);families=set()
  for _ in range(4):
   candidates=[]
   for l,h,c in annotations:
    if (l,h,c) in found:continue
    fresh=(h-l)-int(selected[l:h].sum())
    if fresh*4>=3*(h-l):candidates.append((int(c not in families),fresh,h-l,-l,-c,(l,h,c)))
   if not candidates:break
   elem=max(candidates)[-1];l,h,c=elem;families.add(c);selected[l:h]=True;found.append(elem)
 found.sort()
 return quarters,active,found
def prepare():
 a=read(F/'axis.npz');ids=a['acc'];n=a['length']
 seq={h.split()[0]:s for h,s in seqread(F/'reviewed.fasta')}
 assert list(seq)==list(ids) and all(digest(seq[k])==d for k,d in zip(ids,a['seq_sha256']))
 cleaned=[re.sub('[^ACDEFGHIKLMNPQRSTVWY]','X',seq[k])for k in ids]
 assert np.array_equal([len(s)for s in cleaned],n)
 p=read(F/'pfam_fragments.npz')
 assert str(p['axis_sha256'])==str(a['axis_sha256']) and str(p['coordinate_system'])=='zero-based half-open'
 spans=[[]for _ in ids]
 for i,lo,hi,col in zip(p['row'],p['start'],p['end'],p['column']):
  spans[i].append((int(lo),int(hi),int(col)))
 return cleaned,n,spans,a
def export_plan(seq,n,spans,a,key):
 count=len(n);q=np.zeros((count,4,2),'i4');seg=np.full((count,4,3),-1,'i4');coverage=np.zeros(count,'i4')
 for j,t in enumerate(n):
  qq,mask,ss=segment(int(t),spans[j]);q[j]=qq;coverage[j]=mask.sum()
  if ss:seg[j,:len(ss)]=ss
 assert (coverage>0).sum()==19648 and ((seg[:,:,0]>=0).any(1)==(coverage>0)).all()
 assert np.all((q[:,:,1]-q[:,:,0]).sum(1)==n) and (coverage<=n).all()
 plan=dict(axis_sha256=a['axis_sha256'],length=n,domain_residues=coverage,domain_mask=coverage>0,domain_fraction=(coverage/n).astype('f'),quarter_start=q[:,:,0],quarter_end=q[:,:,1],quarter_mask=q[:,:,1]>q[:,:,0],segment_start=seg[:,:,0],segment_end=seg[:,:,1],segment_column=seg[:,:,2],segment_mask=seg[:,:,0]>=0,unknown_residues=np.asarray([s.count('X')for s in seq],'i4'),coordinates=np.asarray('zero-based half-open'),layers=np.asarray([16,24,33]),key=np.asarray(key))
 print('plan',count,'proteins',n.sum(),'residues',len(jobs(n)),'shards','domain union residues',coverage.sum(),'segments',plan['segment_mask'].sum(),flush=True)
 return plan
def shard_names(j):return ART/f'shard_{j:03d}.npz',ART/f'shard_{j:03d}.json'
def complete(j,rows,key):
 d,p=shard_names(j)
 if not p.exists():return False
 t=json.loads(p.read_bytes())
 assert t['key']==key and t['rows_sha256']==hashlib.sha256(np.asarray(rows,'<i4').tobytes()).hexdigest(),(j,'incompatible preprocessing')
 if not d.exists()or sha(d)!=t['sha256']:return False
 return True
def extract(j,rows,seq,spans,plan,cached,key,iterate,tok,model):
 t0=time.perf_counter()
 assert not complete(j,rows,key)
 a=len(rows);mean=np.zeros((a,3,1280),'f2');dom=np.zeros_like(mean)
 quart=np.zeros((a,4,1280),'f2');segments=np.zeros_like(quart)
 dloc={i:k for k,i in enumerate(rows)};done=set()
 for i,h in iterate(rows,seq,tok,model):
  assert i not in done;done.add(i);k=dloc[i];t=len(seq[i])
  assert tuple(h.shape)==(t,3,1280)
  # The encoder already combined overlapping windows with equal residue weights.
  # Aggregate region vectors with exact interval sums on GPU. No raw hidden tensors are saved.
  q,s,d=segment(t,spans[i])
  pooled=torch.zeros((12,1280),dtype=torch.float32,device=h.device)
  pooled[:3]=h.mean(0)
  if s.any():
   m=torch.as_tensor(s,dtype=torch.float32,device=h.device)
   pooled[3:6]=(m@h.reshape(t,-1)).reshape(3,1280)/int(s.sum())
  for ix,(lo,hi)in enumerate(q):
   if hi>lo:pooled[6+ix]=h[lo:hi,2].mean(0)
  extra=torch.zeros((4,1280),dtype=torch.float32,device=h.device)
  for ix,(lo,hi,col)in enumerate(d):
   extra[ix]=h[lo:hi,2].mean(0)
  combined=torch.cat([pooled[:10],extra]).half().cpu().numpy()
  mean[k]=combined[:3];dom[k]=combined[3:6];quart[k]=combined[6:10];segments[k]=combined[10:]
  del h
 assert len(done)==len(rows)
 for x,m in [(dom,plan['domain_mask'][rows]),(quart,plan['quarter_mask'][rows]),(segments,plan['segment_mask'][rows])]:
  assert np.isfinite(x).all() and np.equal((x!=0).any(-1) if x is not dom else (x!=0).any((1,2)),m).all()
 v=mean.astype('f');u=cached[rows].astype('f')
 c=(u*v).sum(2)/np.linalg.norm(u,axis=2)/np.linalg.norm(v,axis=2)
 assert c.min()>.998,(j,np.nanmin(c))
 dst,m=shard_names(j)
 npz(dst,row=np.asarray(rows,'i4'),domain=dom,quartile=quart,segment=segments,cos=c)
 result=dict(key=key,sha256=sha(dst),rows_sha256=hashlib.sha256(np.asarray(rows,'<i4').tobytes()).hexdigest(),count=len(rows),residues=sum(len(seq[i])for i in rows),elapsed=time.perf_counter()-t0,minimum_replay_cosine=c.min(0).tolist(),peak_vram_bytes=torch.cuda.max_memory_allocated())
 dump(m,result)
 print('shard',j,result,flush=True)
def merge(chunks,plan,key):
 n=len(plan['length']);output=[];acc={}
 for tag,k in [('domain',3),('quartile',4),('segment',4)]:
  name='esm_domain.npy' if tag=='domain'else 'esm_'+tag+'s.npy'
  dst=F/name;output.append(dst)
  acc[tag]=np.lib.format.open_memmap(tmp(dst),mode='w+',dtype='float16',shape=(n,k,1280))
 seen=np.zeros(n,bool);replay=np.zeros((n,3),'f');receipts=[]
 for j,rows in enumerate(chunks):
  assert complete(j,rows,key)
  ds,p=shard_names(j);z=read(ds)
  assert np.array_equal(rows,z['row']) and not seen[rows].any()
  seen[rows]=True;replay[rows]=z['cos']
  for name,arr in acc.items():arr[rows]=z[name]
  receipts.append(json.loads(p.read_bytes()))
 assert seen.all()and replay.min()>.998
 for arr in acc.values():arr.flush()
 del arr
 acc.clear()
 for dst in output:tmp(dst).replace(dst)
 p=F/'esm_regions.npz';npz(p,**plan,replay_cosine=replay);output.append(p)
 final('full/regions',CODE,SOURCES,output,key=key,axis_sha256=str(plan['axis_sha256']),proteins=n,mean_layers=[16,24,33],quartile_and_fragment_layer=33,preprocessing='Exactly the original Phase XII label-free windowing and pooling. Domain covers each native Pfam residue once, even if it appears in more than one annotation. Up to four longest distinct-family-diverse fragments with limited overlap in sequence order. Positional quarters are coordinate controls.',covered_residues=int(plan['domain_residues'].sum()),proteins_with_domain=int(plan['domain_mask'].sum()),available_fragments=int(plan['segment_mask'].sum()),minimum_replay_cosine=replay.min(0).tolist(),shard_work_seconds=sum(r['elapsed']for r in receipts),max_vram_bytes=max(r['peak_vram_bytes']for r in receipts),shards=receipts)
def main():
 global torch
 pa=argparse.ArgumentParser();pa.add_argument('--plan',action='store_true');pa.add_argument('--pilot',action='store_true');pa.add_argument('--merge',action='store_true');pa.add_argument('--vram-gib',type=float,default=8.35)
 args=pa.parse_args();assert 4<=args.vram_gib<=8.6
 key=process_key();seq,n,spans,a=prepare();plan=export_plan(seq,n,spans,a,key);batches=jobs(n)
 if args.plan:return
 if not args.merge:
  # This path imports no training routines, labels, assay tables or outcome-dependent site features.
  import torch
  kernels.torch=torch
  torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  assert torch.cuda.is_available()
  torch.cuda.set_per_process_memory_fraction(min(.98,args.vram_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
  model_setup,iterate=kernels.previous_functions()
  tok,model=model_setup()
  cached=np.load(F/'esm.npy',mmap_mode='r')
  with torch.no_grad():
   for j,rows in enumerate(batches):
    if args.pilot and j>0:return
    if complete(j,rows,key):continue
    extract(j,rows,seq,spans,plan,cached,key,iterate,tok,model)
  del model;torch.cuda.empty_cache()
 merge(batches,plan,key)
if __name__=='__main__':main()
