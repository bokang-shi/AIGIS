"""Reconstruct six fixed donor views for all reviewed rows and test the unmodified Phase XVII interface."""
from feature_core import *
from recipient import DonorAdapter,VIEWS
import scipy.sparse as sp
from collections import defaultdict
import time
ROOT_SOURCE=Path.home()/'Documents/AIGIS/src'
OLD=A/'phase12_expansion_2026-12-16/wide_views/biological.npz'
OD=F/'transfer';OD.mkdir(exist_ok=True)
def encode4(text):
 v=np.frombuffer(text.encode('ascii'),dtype='u1').astype('i4')-65
 return np.unique(v[:-3]+26*(v[1:-2]+26*(v[2:-1]+26*v[3:])))
def mat_from_bags(bags,df):
 w=(np.log((1.+20662)/(1.+df))+1.).astype('f')
 ix=np.concatenate(bags);ptr=np.r_[0,np.cumsum(list(map(len,bags)))]
 a=sp.csr_matrix((w[ix],ix,ptr),shape=(len(bags),len(w)))
 z=np.asarray(a.multiply(a).sum(1)).ravel()
 return a.multiply((1./np.sqrt(np.maximum(z,1e-10)))[:,None]).tocsr()
def sequence(r):
 seqf=U/'UP000005640_9606.fasta.gz'
 seq={h.split('|')[1]:s for h,s in seqread(seqf)}
 seq.update({h.split()[0]:s for h,s in seqread(Z/'supplements.fasta')})
 assert len(seq)==20662
 for k,h in [(x['acc'],x['seq_sha256'])for x in tsv(Z/'working.tsv')]:assert digest(seq[k])==h
 old=set(seq)
 seq.update({h.split()[0]:s for h,s in seqread(F/'reviewed.fasta')})
 df=np.zeros(26**4,'i4');bags={}
 for k,s in seq.items():
  col=encode4(s)
  if k in old:df[col]+=1
  if k in r.idx:bags[k]=col
 r.src.extend([seqf,Z/'supplements.fasta',Z/'working.tsv',F/'reviewed.fasta'])
 return mat_from_bags([bags[k]for k in r.ids],df)
def membership(r,tag):
 uri={'family':'domain_family_human_annotations','mf':'go_molecular_function_human','pathway':'reactome_all_levels_human'}[tag]
 col={'family':'annotation_id','mf':'go_id','pathway':'pathway_id'}[tag];src=BA/(uri+'.tsv.gz');r.src.append(src)
 members=defaultdict(set)
 for x in tsv(src):
  if tag=='mf'and 'NOT'in x['qualifier']:continue
  if tag=='family'and x['source_database']not in ('InterPro','Pfam'):continue
  item=x[col]
  if item and item.lower()!='nan':members[x['uniprot_accession']].add(item)
 df=Counter(t for bag in members.values()for t in bag)
 unseen=set(r.axes['acc'][r.axes['global_id']<0])
 if tag=='family':
  for x in tsv(F/'uniprot_annotations.tsv'):
   if x['acc']in unseen and x['source']in ('InterPro','Pfam'):
    members[x['acc']].add(x['identifier'])
 if tag=='mf':
  src=r.raw(C/'raw/go/HUMAN-uniprot.gaf.gz')
  with gzip.open(src,'rt',encoding='utf-8')as f:
   for line in f:
    if line.startswith('!'):continue
    row=line.strip().split('\t')
    if row[8]=='F'and row[12].split('|')[0]=='taxon:9606'and 'NOT'not in row[3]:
     k=r.aliases.get(row[1])
     if k in unseen:members[k].add(row[4])
 if tag=='pathway':
  src=r.raw(C/'raw/reactome/UniProt2Reactome_All_Levels.txt')
  with src.open('rt',encoding='utf8')as f:
   for line in f:
    if not line.rstrip().endswith('\tHomo sapiens'):continue
    acc,pathway,_=line.split('\t',2);k=r.aliases.get(acc)
    if k in unseen:members[k].add(pathway)
 columns=sorted(set(t for values in members.values()for t in values));ix={t:i for i,t in enumerate(columns)}
 count=np.asarray([df[t]for t in columns],'i4')
 bags=[np.asarray(sorted(ix[t]for t in members[k]),'i4')for k in r.ids]
 return mat_from_bags(bags,count)
def direct(r):
 src=BA/'string_physical_human.tsv.gz'
 r.src.extend([src,E/'physical_all.npz',E/'physical_all_supplement.npz'])
 lookup={}
 for x in tsv(src):
  weight=float(x['weight'])
  if weight<.4:continue
  t=r.idx.get(x['source_uniprot']);u=r.idx.get(x['target_uniprot'])
  if t is None or u is None or t==u:continue
  if t>u:t,u=u,t
  lookup[t,u]=max(weight,lookup.get((t,u),0.))
 graph=sp.triu(restore('physical_all'),k=1,format='coo')
 new=np.r_[r.axes['global_id']<0,np.zeros(len(r.ids)-r.n,bool)]
 for t,u,v in zip(graph.row,graph.col,graph.data):
  if (new[t]or new[u])and v>=.4:lookup[t,u]=float(v)
 loc=np.asarray(list(lookup));w=np.asarray(list(lookup.values()),'f')
 x=sp.csr_matrix((w,(loc[:,0],loc[:,1])),shape=(r.nall,r.nall));return x+x.T
def cached_mean(r):
 total=np.zeros((3,1280),'d');n=0
 for i in range(0,20662,400):
  src=H/f'block_{i:05}.npz';r.src.append(src)
  v=read(src,'mean')['mean'];total+=v.sum(0,dtype='d');n+=len(v)
 assert n==20662
 return (total/n).astype('f')
def replay(n):
 sys.path.insert(0,str(ROOT_SOURCE))
 all_donors=DonorAdapter(F,np.arange(2637),check=False)
 with np.load(OLD,allow_pickle=False)as z:
  assert np.array_equal(z['idx'],all_donors.a['legacy_global_id'])
  base={key:z[key] for key in VIEWS}
 # Check all donor–donor channels, including the 8 unreviewed historical controls.
 high=Counter();total=Counter();cells=Counter();above=Counter()
 for i in range(0,2637,192):
  rows=all_donors.D[i:i+192]
  _,view,_=all_donors._views(rows,True)
  for key in VIEWS:
   delta=np.abs(base[key][i:i+len(rows)]-view[key])
   high[key]=max(high[key],float(delta.max()));total[key]+=float(delta.sum(dtype='d'));cells[key]+=delta.size
   above[key]+=int((delta>2.e-4).sum())
 checks=[dict(view=k,pairs=cells[k],maximum=high[k],mean=total[k]/cells[k],above_threshold=above[k]) for k in VIEWS]
 print(checks,flush=True)
 if any(above.values()):
  dump(OD/'discrepancies.json',checks)
  raise ValueError('Original matrix mismatch')
 donor_t=np.arange(0,2637,7,dtype='i4')[::-1]
 v=DonorAdapter(F,donor_t,check=False)
 recipient=np.where((v.a['t']<0)&~np.isin(v.a['seq_group'],v.a['legacy_seq_group'][donor_t]))[0]
 rows=recipient[np.linspace(0,len(recipient)-1,100,dtype=int)]
 blocks=list(v.blocks(rows,33));one=next(v.blocks(rows,100));two=next(v.blocks(rows,100,sequence_only=True))
 assert one.esm.shape==(len(rows),1280)
 assert np.array_equal(one.esm,np.concatenate([b.esm for b in blocks]))and np.array_equal(one.overlap,np.concatenate([b.overlap for b in blocks]))
 for key in VIEWS:
  assert np.allclose(one.links[key],np.concatenate([b.links[key]for b in blocks]),rtol=1.e-5,atol=5.e-6)
  if key not in ('seq','esm'):assert not np.any(two.links[key]!=0)
 assert not two.overlap.any()
 # Exercise an actual public entrypoint and verify overlap guards on a known donor.
 overlap=v.D[v.D<n][0]
 try:next(v.blocks([overlap]))
 except ValueError:pass
 else:raise AssertionError('Training donor passed as an external row')
 return checks
def main():
 r=Registry();r.src.extend([OLD,Z/'supplements.npz',F/'esm.npy',F/'pfam.npz',F/'legacy_pfam.npz'])
 for key,fn in [('seq',lambda:sequence(r)),('family',lambda:membership(r,'family')),('mf',lambda:membership(r,'mf')),('pathway',lambda:membership(r,'pathway')),('physical',lambda:direct(r)),('pfam',lambda:sp.vstack([sp.load_npz(F/'pfam.npz'),sp.load_npz(F/'legacy_pfam.npz')[~r.axes['legacy_reviewed']]],format='csr'))]:
  t=time.time();x=fn();assert x.shape[0]==r.nall
  dst=OD/(key+'.npz');matrix_write(dst,x);r.out.append(dst);print(key,x.shape,x.nnz,'seconds',round(time.time()-t,2),flush=True);del x
 s=read(Z/'supplements.npz');idx={k:i for i,k in enumerate(s['acc'])}
 p=OD/'index.npz';npz(p,acc=np.asarray(r.ids),forward=r.forward,center=cached_mean(r),axis_sha256=r.axes['axis_sha256'],extra_esm=s['mean'][[idx[k]for k in r.ids[r.n:]]])
 r.out.append(p)
 checks=replay(r.n);q=OD/'parity.tsv';table(q,checks);r.out.append(q)
 final('full/transfer',[W/'feature_core.py',W/'transfer.py',W/'recipient.py'],r.src,r.out,axis_sha256=str(r.axes['axis_sha256']),views=list(VIEWS),source_revision='635623746256a9ca88e7ac137099340606c92008',calculation='Preserve the old 20,662-protein IDF and mean. Hold the original 2,637 donor ordering and self-mask. For newly indexed recipients only, join fresh annotations at the same release. Measured response, chemical and assay fields are absent.',parity=checks)
if __name__=='__main__':main()
