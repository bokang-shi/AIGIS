"""Reconcile native Pfam 39 domain links across the legacy, reference, and reviewed populations."""
from core import *
import scipy.sparse as sp
from collections import defaultdict,Counter
def save(p,x):
 with tmp(p).open('wb')as f:sp.save_npz(f,x,compressed=True)
 tmp(p).replace(p)
def build(ids,groups,labels):
 row=[];col=[]
 for i,k in enumerate(ids):
  hits=sorted(labels[j]for j in groups[k]);row.extend([i]*len(hits));col.extend(hits)
 x=sp.csr_matrix((np.ones(len(row),dtype=np.uint8),(row,col)),shape=(len(ids),len(labels)))
 assert x.has_canonical_format and x.data.max()==1
 return x
def main():
 F=Z/'full';dpath=BA/'interpro_pfam_human_boundaries.tsv.gz';countsfile=BA/'interpro_matches_availability.tsv.gz'
 ad=Z/'uniprot/additional_matches.json';receipt=ad.with_suffix('.receipt.json')
 census=ROOT/'architecture_optimisation/phase17_2026-12-20/protein/annotation_census.tsv'
 source=[Z/'working.tsv',F/'axis.npz',F/'reviewed.fasta',dpath,countsfile,ad,receipt,census]
 check=json.loads(receipt.read_bytes());assert sha(ad)==check['sha256']
 a=read(F/'axis.npz');ids=list(a['acc']);old=list(a['legacy_acc']);oldmd=set(old)
 idx={k:i for i,k in enumerate(ids)}
 review=list(ids[:20327]);assert sum(a['reference'])==len(review)
 work={r['acc']:r for r in tsv(Z/'working.tsv')}
 len_seq={r['acc']:int(r['length'])for r in work.values()}
 md={r['acc']:r['seq_md5'].upper()for r in work.values()}
 oldmd5={v:k for k,v in md.items()}
 for head,s in seqread(F/'reviewed.fasta'):
  k=head.split()[0];len_seq[k]=len(s);h=hashlib.md5(s.encode('ascii')).hexdigest().upper()
  if k in md:assert h==md[k]
  md[k]=h
 groups=defaultdict(set);ipr=defaultdict(set);fragments=defaultdict(set);versions=Counter()
 found={r['uniprot_accession']:r['status']=='found'for r in tsv(countsfile)}
 def put(k,db,ann,lo,hi,version):
  assert 1<=lo<=hi<=len_seq[k],(k,lo,hi)
  if db=='Pfam':
   assert version=='39.0',version
   groups[k].add(ann);fragments[k].add((ann,lo-1,hi))
  elif db=='InterPro':ipr[k].add(ann)
  else:raise ValueError(db)
  versions[db+' '+version]+=1
 for r in tsv(dpath):
  k=r['uniprot_accession'];assert r['sequence_md5'].upper()==md[k] and r['coordinate_system']=='1-based inclusive'
  put(k,r['source_database'],r['annotation_id'],int(r['start']),int(r['end']),r['signature_library_version'])
 extra={r['md5'].upper():r for r in json.loads(ad.read_bytes())['results']}
 assert set(extra)==set(check['identifiers'])
 for k in ids:
  if k in work:continue
  if md[k] in oldmd5:
   org=oldmd5[md[k]];found[k]=found[org]
   groups[k].update(groups[org]);ipr[k].update(ipr[org]);fragments[k].update(fragments[org]);continue
  m=extra[md[k]];found[k]=bool(m['found'])
  for match in m['matches']if m['found']else []:
   if match['source']=='InterPro-N':continue
   sig=match['signature'];lib=sig['signatureLibraryRelease'];e=sig.get('entry')
   for loc in match['locations']:
    for f in loc.get('location-fragments')or[loc]:
     if lib['library'].lower()=='pfam':put(k,'Pfam',sig['accession'],f['start'],f['end'],lib['version'])
     if e:put(k,'InterPro',e['accession'],f['start'],f['end'],lib['version'])
 assert set(ids)<=found.keys()
 classes={};legacy_classes={};rows=[];donors={}
 folds=('prot0','prot1','family1','family2')
 previous={(r['fold'],r['scope']):r for r in tsv(census)}
 for fold in folds:
  p=R17/'ready'/(fold+'.npz')
  # Donor identifiers and precomputed class checks only. No score or label fields.
  z=read(p,'donors','group');donor={old[i]for i in z['donors']};family=set().union(*(groups[k] for k in donor))
  def status(k):return 2 if k in donor else 1 if groups[k]&family else 0 if groups[k] else -1
  legacy_classes[fold]=np.asarray([status(k)for k in old],np.int8)
  assert np.array_equal(np.maximum(0,legacy_classes[fold]),z['group'])
  classes[fold]=np.asarray([status(k)for k in ids],np.int8)
  donors[fold]=dict(source=label(p),indices_sha256=hashlib.sha256(z['donors'].astype('<i4').tobytes()).hexdigest(),donors=len(donor),families=len(family))
  for scope,names in [('catalogue',old),('reviewed',review),('reviewed_off_catalogue',[k for k in review if k not in oldmd]),('reviewed_human',ids),('reviewed_human_off_catalogue',[k for k in ids if k not in oldmd]),('additions',ids[20327:])]:
   x=Counter(status(k)for k in names)
   r=dict(fold=fold,scope=scope,accessions=len(names),direct=x[2],linked=x[1],unlinked=x[0]+x[-1],other_Pfam=x[0],no_Pfam=x[-1])
   if (fold,scope)in previous:
    for key in list(r)[2:]:assert r[key]==int(previous[fold,scope][key]),(fold,scope,key,r[key],previous[fold,scope][key])
   if fold=='prot1':print(r,flush=True)
   rows.append(r)
 out=[]
 for db,lookup in [('pfam',groups),('interpro',ipr)]:
  names=sorted(set().union(*(lookup[k]for k in set(ids)|set(old))))
  cmap={k:i for i,k in enumerate(names)};X=build(ids,lookup,cmap);L=build(old,lookup,cmap)
  src=F/('legacy_'+db+'.npz');save(src,L);out.append(src)
  assert (X[a['legacy_to_row'][a['legacy_reviewed']]]!=L[a['legacy_reviewed']]).nnz==0
  print(db,X.shape,X.nnz,'annotated',np.sum(X.getnnz(axis=1)>0))
  for f0,n in [(F,len(ids)),(Z,len(review))]:
   dest=f0/(db+'.npz');save(dest,X[:n]);out.append(dest)
   npmeta=f0/(db+'_meta.npz');out.append(npmeta)
   extra={} if db!='pfam'else {**{k:x[:n]for k,x in classes.items()},**{'legacy_'+k:x for k,x in legacy_classes.items()}}
   npz(npmeta,names=np.asarray(names),acc=np.asarray(ids[:n]),axis_sha256=np.asarray(digest('\n'.join(ids[:n])+'\n')),found=np.asarray([found[k]for k in ids[:n]],bool),annotated=X[:n].getnnz(axis=1)>0,**extra)
  if db=='pfam':
   rowid=[];colid=[];start=[];end=[]
   for i,k in enumerate(ids):
    for fam,lo,hi in sorted(fragments[k],key=lambda t:(t[1],t[2],t[0])):
     rowid.append(i);colid.append(cmap[fam]);start.append(lo);end.append(hi)
   p=F/'pfam_fragments.npz';out.append(p)
   npz(p,row=np.asarray(rowid,'i4'),column=np.asarray(colid,'i4'),start=np.asarray(start,'i4'),end=np.asarray(end,'i4'),coordinate_system=np.array('zero-based half-open'),axis_sha256=a['axis_sha256'])
 p=F/'domain_coverage.tsv';out.append(p);table(p,rows)
 final('full/domains',[W/'domains.py',W/'matches.py'],source,out,versions=dict(versions),donors=donors,missing_unannotated='A domain link requires a native annotated Pfam match. No Pfam annotation is labelled -1, independently of availability in other modalities.',status={'-1':'no Pfam','0':'other Pfam','1':'shared donor Pfam','2':'direct donor'},axis_sha256=str(a['axis_sha256']))
if __name__=='__main__':main()
