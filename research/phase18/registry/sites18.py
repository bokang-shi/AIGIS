"""Swiss-Prot annotated-position pools in the reviewed-human registry.

Canonical records only. Controls match amino-acid composition, mask and length
within each protein. This is a modern annotation sensitivity analysis. The
contemporary annotations are never training labels, nor time-vetoed features.
"""
from core import *
from regions import prepare,jobs
import full_esm as kernels
import re,collections,time,argparse
F=Z/'full'
D=F/'sites';D.mkdir(exist_ok=True)
U=Z/'uniprot/human_sites.tsv.gz'
META=U.with_name(U.name+'.receipt.json')
P=F/'sites18.npz';L=F/'site_roles18.npz'
FILES=[F/'axis.npz',F/'reviewed.fasta',F/'pfam_fragments.npz',F/'reviewed.tsv',U,META]
CODE=[W/'core.py',W/'sites18.py',W/'source_sites18.py',W/'regions.py']
SLOTS=('ligand','active','context','experiment')
ROLE=('ligand','reaction','chebi','cofactor','ec3')
SEED=184893
WIDTH=112
def site_lists(row,n,stats):
 sets=[set() for _ in SLOTS]
 for j,(key,tag) in enumerate([('Binding site','BINDING'),('Active site','ACT_SITE')]):
  parts=re.split(r'(?:^|; )'+tag+' ',row[key])
  assert parts[0]==''
  for record in parts[1:]:
   span=record.split(';')[0]
   if ':' in span:
    assert re.fullmatch(r'[A-Z0-9]+-\d+:\d+(?:\.\.\d+)?',span),span
    stats['ignored_alt_isoform']+=1;continue
   a=span.split('..');lo=int(a[0]);hi=int(a[-1]);assert len(a)<=2 and 1<=lo<=hi<=n
   positions=range(lo-1,hi)
   sets[j].update(positions)
   if 'ECO:0000269' in record:sets[3].update(positions)
   stats['canonical_'+tag]+=1
 sets[2]={u for i in sets[0]|sets[1] for u in range(max(0,i-3),min(i+4,n))}
 return sets
def roles(row):
 return (re.findall(r'/ligand_id="ChEBI:CHEBI:(\d+)"',row['Binding site']),
         re.findall(r'Rhea:RHEA:(\d+)',row['Catalytic activity']),
         re.findall(r'ChEBI:CHEBI:(\d+)',row['Catalytic activity']),
         re.findall(r'ChEBI:CHEBI:(\d+)',row['Cofactor']),
         re.findall(r'(?:^|; )(\d+\.\d+\.\d+)\.',row['EC number']))
def plan():
 key=digest(json.dumps(files(CODE+FILES),sort_keys=True))
 if P.exists() and L.exists() and (F/'sites18.json').is_file():
  m=json.loads((F/'sites18.json').read_bytes())
  assert m['key']==key and m['outputs']==files([P,L])
  return
 receipt=json.loads(META.read_bytes())
 assert receipt['release']==RELEASE and receipt['sha256']==sha(U)
 seq,n,_,a=prepare();idx={k:j for j,k in enumerate(a['acc'])}
 sources=list(tsv(U));rows=list(tsv(F/'reviewed.tsv'))
 assert len(sources)==len(idx)==len(rows)==len({r['Entry'] for r in sources})
 stats=collections.Counter();mapping=collections.defaultdict(list)
 pos=np.full((len(n),4,WIDTH),-1,'i4');ref=pos.copy();counts=np.zeros((len(n),4),'i4')
 overlap=np.zeros_like(counts)
 gen=np.random.default_rng(SEED)
 for r in sorted(sources,key=lambda v:idx[v['Entry']]):
  i=idx[r['Entry']];v=rows[i]
  assert v['acc']==r['Entry'] and int(r['Length'])==n[i]
  assert int(r['Sequence version'])==int(v['seq_version']) and int(r['Entry version'])==int(v['entry_version'])
  for tag,values in zip(ROLE,roles(r)):
   for x in sorted(set(values)):mapping[(tag,x)].append(i)
  sets=site_lists(r,int(n[i]),stats)
  if not any(sets):continue
  letters=np.frombuffer(seq[i].encode('ascii'),dtype='u1')
  for j,z in enumerate(sets):
   if not z:continue
   sel=np.asarray(sorted(z),'i4');counts[i,j]=len(sel)
   if len(sel)>WIDTH:
    sel=np.sort(gen.choice(sel,size=WIDTH,replace=False));stats['truncated_'+SLOTS[j]]+=1
   # Draw from the whole protein including the annotated residues. Excluding
   # them would make exact matching impossible for rare amino acids.
   ids,k=np.unique(letters[sel],return_counts=True)
   control=np.sort(np.concatenate([gen.choice(np.flatnonzero(letters==letter),size=size,replace=False)for letter,size in zip(ids,k)]))
   assert len(np.unique(control))==len(sel) and np.array_equal(np.sort(letters[sel]),np.sort(letters[control]))
   pos[i,j,:len(sel)]=sel;ref[i,j,:len(sel)]=control
   overlap[i,j]=len(np.intersect1d(sel,control))
 mask=counts>0
 assert np.all((pos>=0)==(ref>=0)) and np.all((pos>=0).sum(-1)==counts.clip(max=WIDTH))
 assert np.array_equal(mask[:,2],mask[:,:2].any(1))
 assert np.all(~mask[:,3]|mask[:,2])
 npz(P,acc=a['acc'],axis_sha256=a['axis_sha256'],key=key,mask=mask,count=counts,
    names=SLOTS,positions=pos,control_positions=ref,overlap=overlap,coordinate_system='zero-based, -1 padding',seed=SEED)
 keys=sorted(mapping)
 npz(L,acc=a['acc'],axis_sha256=a['axis_sha256'],key=key,names=ROLE,category=[k for k,x in keys],
     labels=[x for k,x in keys],row=np.concatenate([mapping[k] for k in keys]).astype('i4'),
     col=np.repeat(np.arange(len(keys),dtype='i4'),[len(mapping[k]) for k in keys]))
 covered=mask.any(1);outside=a['t']<0
 report=dict(key=key,positions=dict(stats),proteins=int(covered.sum()),offaxis=int((covered&outside).sum()),
   slots=mask.sum(0).tolist(),slots_offaxis=mask[outside].sum(0).tolist(),residues=int(n[covered].sum()),
   control_overlap=(overlap.sum(0)/np.minimum(counts,WIDTH).sum(0)).tolist(),
   role_vocab=dict(collections.Counter(k for k,x in keys)),width=WIDTH,
   warning='Annotation visibility and current curation can encode research attention. No query chemistry used in these positional masks.')
 final('full/sites18',CODE[1:],FILES,[P,L],**report)
 print(report,flush=True)
def shard(j):return D/f'pool{j:02d}.npz',D/f'pool{j:02d}.json'
def stamp_rows(ids):return hashlib.sha256(ids.astype('<i4').tobytes()).hexdigest()
def valid(j,ids,key):
 f,m=shard(j)
 if not m.exists()or not f.is_file():return False
 obj=json.loads(m.read_bytes())
 if obj['key']!=key or obj['rows']!=stamp_rows(ids):raise ValueError('pool signature changed')
 return obj['sha256']==sha(f)
def one(ids,j,key,s,cached,seq,tok,model,iterate):
 import torch
 t=time.perf_counter();out=np.zeros((len(ids),2,4,1280),'f2')
 hsel=torch.as_tensor(s[ids],device='cuda',dtype=torch.long)
 replay=np.zeros((len(ids),3),'f')
 loc={i:w for w,i in enumerate(ids)}
 with torch.inference_mode():
  for i,h in iterate(ids.tolist(),seq,tok,model):
   assert len(seq[i])==len(h)
   r=loc[i];a=hsel[r];sel=(a>=0).unsqueeze(-1)
   pool=(h[a.clamp_min(0),2].float()*sel).sum(2)/sel.sum(2).clamp_min(1)
   z=torch.cat([h.float().mean(0),pool.reshape(8,1280)]).half().cpu().numpy()
   x=cached[i].astype('f');y=z[:3].astype('f')
   replay[r]=(x*y).sum(1)/np.linalg.norm(x,axis=-1)/np.linalg.norm(y,axis=-1)
   out[r]=z[3:].reshape(2,4,1280)
 assert np.array_equal((out!=0).any(-1),(s[ids]>=0).any(-1)) and np.isfinite(out).all() and replay.min()>.998
 p,m=shard(j);npz(p,row=ids.astype('i4'),replay=replay,hidden=out)
 obj=dict(key=key,rows=stamp_rows(ids),sha256=sha(p),count=len(ids),seconds=round(time.perf_counter()-t,2),
       low=float(replay.min()),peak_bytes=torch.cuda.max_memory_allocated())
 dump(m,obj);print(j,len(ids),obj['seconds'],obj['low'],flush=True)
def extract(pilot=False):
 import torch
 source=[P,F/'esm.npy',kernels.src,kernels.weights/'snapshot.json']
 key=digest(json.dumps(files([*CODE,W/'full_esm.py',*source]),sort_keys=True))
 seq,n,_,a=prepare();p=read(P)
 assert np.array_equal(a['acc'],p['acc'])
 ids=np.flatnonzero(p['mask'].any(1));chunks=[ids[v]for v in jobs(n[ids])]
 s=np.stack([p['positions'],p['control_positions']],1)
 cached=np.load(F/'esm.npy',mmap_mode='r')
 print('shards',len(chunks),flush=True)
 pending=[j for j,ix in enumerate(chunks)if not valid(j,ix,key)]
 if pending:
  kernels.torch=torch;torch.set_num_threads(1)
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  torch.cuda.set_per_process_memory_fraction(min(.98,8.3*2**30/torch.cuda.get_device_properties(0).total_memory))
  setup,iterate=kernels.previous_functions();tok,model=setup()
  for j in pending:
   one(chunks[j],j,key,s,cached,seq,tok,model,iterate)
   if pilot:return
  del model;torch.cuda.empty_cache()
 replay=np.zeros((len(n),3),'f');seen=np.zeros(len(n),bool)
 receipts=[]
 for j,ix in enumerate(chunks):
  assert valid(j,ix,key)
  f,m=shard(j);z=read(f,'row','replay')
  assert np.array_equal(z['row'],ix) and not seen[ix].any()
  replay[ix]=z['replay'];seen[ix]=True;receipts.append(json.loads(m.read_bytes()))
 assert np.array_equal(seen,p['mask'].any(1)) and replay[seen].min()>.998
 # Store rows compactly. Unannotated proteins have no implied zero affinity.
 outputs=[]
 for channel,filename in enumerate(('esm_sites.npy','esm_sites_control.npy')):
  mat=np.zeros((len(ids),4,1280),'f2')
  for j,ix in enumerate(chunks):mat[np.searchsorted(ids,ix)]=read(shard(j)[0],'hidden')['hidden'][:,channel]
  assert np.array_equal((mat!=0).any(-1),p['mask'][ids]) and np.isfinite(mat).all()
  f=F/filename;npy(f,mat);outputs.append(f)
 f=F/'esm_sites.npz';npz(f,acc=a['acc'],axis_sha256=a['axis_sha256'],key=key,context_key=p['key'],row=ids,
                      layer=33,names=SLOTS,mask=p['mask'],replay_cosine=replay);outputs.append(f)
 final('full/esm_sites',CODE[1:]+[W/'full_esm.py'],source,outputs,protein_count=len(ids),shards=receipts,
        min_replay=replay[seen].min(0).tolist(),key=key,control='Identical per-slot residue count and amino acid composition within each protein')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--extract',action='store_true');ap.add_argument('--pilot',action='store_true')
 opt=ap.parse_args();plan()
 if opt.extract:extract(opt.pilot)
