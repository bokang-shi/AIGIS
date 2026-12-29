"""Source-separated human interaction evidence, degree controls and explicit publication provenance."""
from feature_core import *
from collections import defaultdict
import array,zipfile,contextlib
def remap(r):
 allmap=defaultdict(set)
 for row in tsv(F/'aliases.tsv'):allmap[row['alias']].add(row['acc'])
 string=defaultdict(set);stats=Counter()
 for row in tsv(F/'uniprot_annotations.tsv'):
  if row['source']=='STRING'and row['identifier'].startswith('9606.'):string[row['identifier']].add(row['acc'])
 source=r.raw(C/'raw/string/9606.protein.aliases.v12.5.txt.gz')
 with gzip.open(source,'rt',encoding='utf8')as file:
  next(file)
  for line in file:
   items=line.rstrip('\r\n').split('\t')
   if len(items)!=3:continue
   sid,name,provenance=items
   if name not in allmap:continue
   if 'uniprot'not in provenance.lower() and 'swiss'not in provenance.lower():continue
   string[sid].update(allmap[name])
 d={k.encode('ascii'):r.idx[next(iter(v))] for k,v in string.items()if len(v)==1 and next(iter(v))in r.idx}
 stats['unambiguous_mapped']=len(d);stats['ambiguous']=sum(len(v)>1 for v in string.values())
 path=F/'string_mapping.tsv'
 table(path,(dict(string_id=k,possible_accessions=';'.join(sorted(v)),state='ambiguous' if len(v)>1 else 'mapped' if k.encode('ascii')in d else 'outside')for k,v in sorted(string.items())))
 r.out.append(path)
 print('STRING identity crosswalk',stats,flush=True)
 return allmap,d,dict(stats)
def collapse(key,w,n):
 keep=np.flatnonzero(w>0);x=key[keep];y=w[keep]
 order=np.argsort(x,kind='stable');y=y[order];x=x[order]
 starts=np.r_[0,np.flatnonzero(x[1:]!=x[:-1])+1]
 edge=x[starts];val=np.maximum.reduceat(y,starts)
 m=sp.csr_matrix((val.astype('f')/1000,(edge//n,edge%n)),shape=(n,n))
 return m+m.T
def string(r,d,physical):
 suffix='physical'if physical else 'functional'
 file='9606.protein.'+('physical.'if physical else '')+'links.detailed.v12.5.txt.gz'
 src=r.raw(C/'raw/string'/file)
 channels=['experimental','database','combined_score']if physical else ['coexpression','experimental','combined_score']
 scores={k:array.array('H')for k in channels};ix=array.array('I')
 assert ix.itemsize==4
 stats=Counter()
 with gzip.open(src,'rb')as f:
  header=next(f).decode('ascii').strip().split();ind=[(scores[k],header.index(k))for k in channels]
  for line in f:
   fields=line.split();a=fields[0];b=fields[1]
   if a>=b:continue
   stats['native_pairs']+=1
   i=d.get(a);j=d.get(b)
   if i is None or j is None:continue
   if i==j:stats['self_pairs']+=1;continue
   if i>j:i,j=j,i
   ix.append(i*r.nall+j)
   for x,field in ind:x.append(int(fields[field]))
 k=np.frombuffer(ix,'u4')
 stats['mapped_native_pairs']=len(k)
 print('STRING',suffix,dict(stats),flush=True)
 def channel(name):return np.frombuffer(scores[name],dtype=np.uint16)
 if physical:
  direct=collapse(k,channel('experimental'),r.nall)
  curated=collapse(k,np.maximum(channel('experimental'),channel('database')),r.nall)
  combined=collapse(k,channel('combined_score'),r.nall)
  r.emit('physical',direct,r.ids,'STRING physical experimental channel only, no text channel.',True)
  r.emit('physical_curated',curated,r.ids,'STRING physical max of experimental and database. Knowledge confounding possible.',True)
  r.emit('physical_all',combined,r.ids,'STRING physical combined score, includes text and knowledge. Sensitivity only.',True)
 else:
  for code,info in [('coexpression','STRING expression channel only. Correlated annotations likely.'),('experimental','STRING experimental evidence channel. Neither physical specificity nor independence guaranteed.'),('combined_score','STRING integrated functional evidence includes text and knowledge. Sensitivity only.')]:
   m=collapse(k,channel(code),r.nall)
   assert 0<=m.data.min()and m.data.max()<=1
   r.emit('string_'+code,m,r.ids,info,True)
   del m
 return dict(stats)
def biogrid(r,allmap):
 f=r.raw(C/'raw/biogrid/BIOGRID-ORGANISM-5.0.264.tab3.zip')
 stats=Counter();pairs=array.array('I');ref=array.array('I');low=array.array('B');papers={}
 with zipfile.ZipFile(f)as z:
  names=[k for k in z.namelist()if 'Homo_sapiens' in k and k.endswith('.tab3.txt')]
  assert len(names)==1
  with z.open(names[0])as f0:
   header=next(f0).decode('utf-8').strip().split('\t')
   assert (header[12],header[14],header[15],header[16],header[17],header[23],header[26])==('Experimental System Type','Publication Source','Organism ID Interactor A','Organism ID Interactor B','Throughput','SWISS-PROT Accessions Interactor A','SWISS-PROT Accessions Interactor B')
   for line in f0:
    row=line.decode('utf-8').split('\t')
    if row[12].lower()!='physical' or row[15]!='9606'or row[16]!='9606':continue
    stats['physical_human']+=1
    hits=[]
    for a in (23,26):
     known=set()
     for key in (row[a]+'|'+row[a+1]).split('|'):
      if key in allmap:known.update(allmap[key])
     hits.append(known)
    if any(len(v)>1 for v in hits):stats['ambiguous']+=1;continue
    if any(not v for v in hits):stats['unmapped']+=1;continue
    i,j=(r.idx.get(next(iter(v)))for v in hits)
    if i is None or j is None:stats['outside']+=1;continue
    if i==j:stats['self']+=1;continue
    if i>j:i,j=j,i
    paper=row[14];ref.append(papers.setdefault(paper,len(papers)))
    low.append(int(row[17].lower()=='low throughput'))
    pairs.append(i*r.nall+j)
 stats['mapped_nonself_records']=len(pairs);stats['publications_including_unknown']=len(papers)
 pair=np.frombuffer(pairs,'u4');papers_idx=np.frombuffer(ref,'u4');low=np.frombuffer(low,'u1')>0
 ids=list(papers);p=E/'biogrid_publications.npz'
 # Retain all mapped nonself links by evidence source so a held-study filter can be imposed before graph projection.
 npz(p,axis_sha256=r.axes['axis_sha256'],i=(pair//r.nall).astype('i4'),j=(pair%r.nall).astype('i4'),publication_id=papers_idx,publications=np.asarray(ids),low_throughput=low,universe=np.asarray(r.ids))
 r.out.append(p)
 pubid=np.asarray([k.startswith('PUBMED:')and k[7:].isdigit() for k in ids],bool)
 for mask,name,comment in [(pubid[papers_idx],'biogrid','BioGRID human physical evidence by unique indexed publication. Literature and screen confounding possible.'),(pubid[papers_idx]&low,'biogrid_low','BioGRID physical, low throughput only. Literature and study coverage confounding possible.')]:
  v=np.unique(pair[mask].astype('u8')*len(ids)+papers_idx[mask])
  edge,wgt=np.unique(v//len(ids),return_counts=True)
  score=np.log1p(wgt).astype('f')
  m=sp.csr_matrix((score,(edge//r.nall,edge%r.nall)),shape=(r.nall,r.nall))
  r.emit(name,m+m.T,r.ids,comment,True)
 return dict(stats)
def main():
 r=Registry();allmap,d,ids=remap(r)
 hist=dict(string_mapping=ids)
 hist['string_physical']=string(r,d,True)
 hist['biogrid_physical']=biogrid(r,allmap)
 hist['string_functional']=string(r,d,False)
 r.record('networks',dict(filters=hist,aggregation='STRING reports each available evidence component separately. Remove loops, take maximum across aliases, then symmetrize. BioGRID uses log(1 + distinct PubMed IDs) per physical pair. Source-specific graphs are not summed. Absence is unobserved. No pharmacology, clinical or compound features are used.',caution='Current annotation and study propensity, including indirect literature or drug-related signals, may affect all sources. STRING integrated scores include text mining. Use independent evidence masks for historical claims.'))
if __name__=='__main__':main()
