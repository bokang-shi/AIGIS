"""Cross-check reviewed human primary accessions, aliases, gene links and historical component differences."""
from core import *
from collections import defaultdict,Counter
import re,datetime
F=Z/'full'
G=Z/'uniprot'
DAT=U/'UP000005640_9606.dat.gz'
XKEY={'HGNC','GeneID','Ensembl','STRING','ComplexPortal','Reactome','BioGRID','AlphaFoldDB','GO','Pfam','InterPro'}
def iterate_dat():
 # Read the primary protein identity/feature fields only, independently of the historical DAT parser.
 row=[]
 drs=tuple((b'DR   '+x.encode()+b';')for x in XKEY)
 with gzip.open(DAT,'rb')as f:
  for line in f:
   if line.startswith((b'ID   ',b'DT   ',b'AC   ',b'CC   ',b'OX   ',b'SQ   ',b'     ')) or line.startswith(drs):row.append(line)
   elif line.startswith(b'//'):
    yield b''.join(row).decode('utf8')
    row=[]
 assert not row
def getint(x):return int(x)
def datrec(block):
 hd=block.split('\n',1)[0].split()
 review=hd[2]=='Reviewed;'
 acs=[x.strip() for line in re.findall('^AC   (.*)',block,re.M) for x in line.split(';') if x.strip()]
 assert 'NCBI_TaxID=9606' in block
 sv=re.search('^DT   (.*?), sequence version ([0-9]+)',block,re.M)
 ev=re.search('^DT   (.*?), entry version ([0-9]+)',block,re.M)
 seq=''.join(re.findall('^     (.*)',block,re.M)).replace(' ','')
 assert len(seq)==int(hd[3])
 cc=' '.join(re.findall('^CC   (.*)',block,re.M))
 iso={}
 for term,tag in re.findall('IsoId=([^;]+); +Sequence=([^;]+)',cc):
  for k in term.split(','):iso[k.strip()]=tag.strip()
 refs=defaultdict(set)
 for dr in re.findall('^DR   (.*)',block,re.M):
  fields=dr.split('; ');kind=fields[0]
  if kind=='Ensembl':
   for group in re.findall('ENSG[0-9]+',dr):refs[kind].add(group)
  elif kind=='GO':refs['GO_'+fields[2][0]].add(fields[1])
  else:refs[kind].add(fields[1])
 return dict(acc=acs[0],source='reference_DAT',reviewed=review,aliases=set(acs[1:]),isoforms=iso,entry=int(ev[2]),sv=int(sv[2]),date=datetime.datetime.strptime(ev[1],'%d-%b-%Y').date().isoformat(),seq_date=datetime.datetime.strptime(sv[1],'%d-%b-%Y').date().isoformat(),seq_sha256=digest(seq),refs=refs)
def jsonrec(r,file):
 assert r['organism']['taxonId']==9606 and r['primaryAccession']
 iso={}
 for c in r.get('comments',[]):
  for t in c.get('isoforms',[]):
   for k in t.get('isoformIds',[]):iso[k]=t.get('isoformSequenceStatus','unknown')
 refs=defaultdict(set)
 for q in r.get('uniProtKBCrossReferences',[]):
  kind=q['database']
  if kind not in XKEY:continue
  if kind=='Ensembl':
   for prop in q.get('properties',[]):
    if prop.get('key')=='GeneId':refs[kind].add(prop['value'].split('.')[0])
  elif kind=='GO':
   for prop in q.get('properties',[]):
    if prop.get('key')=='GoTerm':refs['GO_'+prop['value'][0]].add(q['id'])
  else:refs[kind].add(q['id'])
 a=r['entryAudit']
 return dict(acc=r['primaryAccession'],source=file,reviewed='Swiss-Prot'in r['entryType'],aliases=set(r.get('secondaryAccessions',[])),isoforms=iso,entry=a['entryVersion'],sv=a['sequenceVersion'],date=a['lastAnnotationUpdateDate'],seq_date=a['lastSequenceUpdateDate'],seq_sha256=digest(r['sequence']['value']),refs=refs)
def main():
 verify_download(DAT)
 files_in=[DAT,F/'reviewed.tsv',Z/'working.tsv',F/'axis.npz']
 frows={r['acc']:r for r in tsv(F/'reviewed.tsv')}
 wrows={r['acc']:r for r in tsv(Z/'working.tsv')}
 db={}
 for block in iterate_dat():
  rec=datrec(block)
  assert rec['acc']not in db and rec['seq_sha256']==wrows[rec['acc']]['seq_sha256']
  db[rec['acc']]=rec
 assert len(db)==20652
 for p in sorted(G.glob('extra_*.json.gz')):
  files_in.append(p);m=p.with_name(p.name+'.receipt.json')
  assert json.loads(m.read_bytes())['sha256']==sha(p)
  for r in json.load(gzip.open(p,'rt',encoding='utf8'))['results']:
   rec=jsonrec(r,p.name);assert rec['acc'] not in db
   db[rec['acc']]=rec
 for k in sorted(wrows.keys()-db.keys()):
  p=U/'supplemental'/(k+'.json');verify_download(p);files_in.append(p);rec=jsonrec(json.loads(p.read_bytes()),p.name)
  db[rec['acc']]=rec;assert k==rec['acc']and rec['seq_sha256']==wrows[k]['seq_sha256']
 assert db.keys()==wrows.keys() | frows.keys()
 assert {k for k,e in db.items()if e['reviewed']}==set(frows)
 for k,q in frows.items():
  e=db[k]
  assert e['sv']==int(q['seq_version']) and e['entry']==int(q['entry_version']) and e['seq_sha256']==q['seq_sha256']
 print('release entries and sequence digests match',len(frows),flush=True)
 aliases=defaultdict(set);links=[]
 for k,r in db.items():
  for typ,mm in [('primary',{k:''}),('secondary',{a:''for a in r['aliases']}),('isoform',r['isoforms'])]:
   for name,status in mm.items():
    aliases[name].add(k);links.append(dict(alias=name,relationship=typ,acc=k,row=frows.get(k,{}).get('row',''),reviewed=int(r['reviewed']),sequence_status=status,source=r['source']))
 for row in links:row['possible_parents']=len(aliases[row['alias']])
 out=[];p=F/'aliases.tsv';out.append(p);table(p,sorted(links,key=lambda x:(x['alias'],x['acc'],x['relationship'])))
 def join(xs):return ';'.join(sorted(xs))
 def expanded(k):
  r=db[k];X=r['refs'];entry=frows.get(k,{});m=wrows.get(k,{})
  return dict(acc=k,row=entry.get('row',''),t=m.get('t',''),global_id=m.get('global_id',''),reviewed=int(r['reviewed']),taxon=9606,entry_version=r['entry'],last_update=r['date'],seq_version=r['sv'],seq_update=r['seq_date'],secondary=join(r['aliases']),isoforms=join(r['isoforms']),gene=entry.get('gene',m.get('gene','')),hgnc=join(X['HGNC']),gene_id=join(X['GeneID']),ensembl_gene=join(X['Ensembl']),chembl=m.get('primary_chembl',''),seq_sha256=r['seq_sha256'],source=r['source'])
 p=F/'identities.tsv';out.append(p);table(p,(expanded(k)for k in list(frows)+sorted(db.keys()-frows.keys())))
 def refs():
  for k in sorted(db):
   for source,values in sorted(db[k]['refs'].items()):
    if source in {'HGNC','Ensembl','GeneID'}:continue
    for t in sorted(values):yield dict(acc=k,source=source,identifier=t)
 p=F/'uniprot_annotations.tsv';out.append(p);table(p,refs())
 # Historical original chemical association catalogue is audited only by protein identity.
 mpath=BIO/'master_protein_mapping.tsv';cpath=C/'raw/chembl34/target_components.tsv.gz';alt=G/'alternate_human.fasta.gz'
 files_in.extend([mpath,cpath,alt])
 comp={r['chembl_target_id']:r for r in tsv(mpath)}
 chems={r['chembl_target_id']:r for r in tsv(cpath)if r['chembl_target_id']in comp}
 other={h.split('|')[1]:digest(s)for h,s in seqread(alt)}
 assert len(comp)==len(chems)==2639
 adjud=[]
 for cid,x in comp.items():
  c=chems[cid];k=x['uniprot_accession'];original=x['original_uniprot_accession']
  assert c['original_uniprot_accession']==original and int(c['component_tax_id'])==9606
  q=digest(c['sequence']);h=db[k]['seq_sha256']if k else ''
  matches=[a for a,b in other.items()if a.startswith(k+'-')and b==q]if k else []
  resolved='';why=''
  if k:
   assert (x['chembl_canonical_sequence_equal']=='True')==(q==h)
   if q==h:resolved='canonical_exact'
   elif matches:resolved='alternate_isoform_exact'
   else:resolved='sequence_unresolved'
  else:
   p=U/'supplemental'/(original+'.json');verify_download(p);files_in.append(p)
   r=json.loads(p.read_bytes())
   resolved='historical_'+r['inactiveReason']['inactiveReasonType'].lower();why=r['inactiveReason'].get('deletedReason','')
   assert original not in aliases
  adjud.append(dict(chembl=cid,original=original,acc=k,t=wrows.get(k,{}).get('t',''),row=frows.get(k,{}).get('row',''),legacy_ok=wrows.get(k,{}).get('legacy_ok',''),in_reviewed=int(k in frows),status=resolved,matching_alternates=join(matches),chembl_length=len(c['sequence']),canonical_length=wrows.get(k,{}).get('length',''),chembl_sha256=q,canonical_sha256=h,explanation=why))
 p=F/'legacy_adjudication.tsv';out.append(p);table(p,adjud)
 p=F/'legacy_exceptions.tsv';out.append(p);table(p,(x for x in adjud if x['status']!='canonical_exact' or x['in_reviewed']==0 or x['acc']in ('O95278','P06881')))
 counts=dict(reviewed=len(frows),reference_entries=20652,mapped_old=2637,reviewed_with_isoforms=sum(bool(db[k]['isoforms'])for k in frows),alternate_ids=len({z['alias']for z in links if z['reviewed'] and z['relationship']=='isoform'}),ambiguous_aliases=sum(len(x)>1 for x in aliases.values()),legacy=dict(Counter(r['status']for r in adjud)))
 print(counts,flush=True)
 final('full/identity',[W/'identity.py',W/'isoform_download.py',W/'extra_download.py'],files_in,out,counts=counts,scope='Full human reviewed primary accessions, plus historical unreviewed entries solely for reconciliation. No historical assay remapping.',axis_sha256=str(read(F/'axis.npz','axis_sha256')['axis_sha256']))
if __name__=='__main__':main()
