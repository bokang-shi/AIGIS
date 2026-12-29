"""Stream two archived releases. Keep reviewed human functional evidence only.

No assay records, challenge data, compound labels or benchmark identifiers are
read by this collector. It never saves a local copy of the full Swiss-Prot tar.
"""
from pathlib import Path
import argparse,datetime as dt,time,csv,gzip,hashlib,io,json,os,re,sys,tarfile
import urllib.request as url
import xml.etree.ElementTree as xml
ROOT=Path(os.getenv('RUN',Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'))
STORE=ROOT/'chemistry'/'nov2023'
U='https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2023_05/knowledgebase/'
C='https://ftp.ebi.ac.uk/pub/databases/chebi/archive/chebi_legacy/archive/rel227/Flat_file_tab_delimited/'
ARCHIVE='uniprot_sprot-only2023_05.tar.gz'
N=1609024157
MD='6e3c6b8ed55cddd93813a794c97d4b20'
def now():return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
def stamp(*args):print(now(),*args,flush=True)
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):
 q=p.with_suffix('.partial.json');q.write_text(json.dumps(obj,indent=1,sort_keys=True)+'\n',encoding='utf8');q.replace(p)
def stream_to(out):
 return gzip.GzipFile(filename='',mode='wb',compresslevel=5,mtime=0,fileobj=out)
class Archive:
 def __init__(self):
  self.n=0;self.h=hashlib.md5(usedforsecurity=False);self.s=hashlib.sha256()
  self.meta=None;self.f=None;self.block=16*2**20
 def read(self,n):
  assert n>=0
  if self.n==N:return b''
  for step in range(6):
   try:
    if self.f is None:
     self.stop=min(N,self.n+self.block)
     head={'Range':f'bytes={self.n}-{self.stop-1}','Accept-Encoding':'identity'}
     f=url.urlopen(url.Request(U+ARCHIVE,headers=head),timeout=45)
     assert f.status==206 and f.getheader('Content-Range')==f'bytes {self.n}-{self.stop-1}/{N}'
     key=dict(etag=f.getheader('ETag'),modified=f.getheader('Last-Modified'))
     if self.meta is None:self.meta=key
     assert self.meta==key
     self.f=f
    out=self.f.read(min(n,self.stop-self.n))
    if not out:raise OSError('Interrupted transfer')
    self.n+=len(out);self.h.update(out);self.s.update(out)
    if self.n==self.stop:
     self.f.close();self.f=None
     if self.n%(self.block*4)==0 or self.n==N:stamp('streamed',self.n,N)
    return out
   except (OSError,EOFError,RuntimeError)as ex:
    if self.f is not None:self.f.close();self.f=None
    if step==5:raise
    stamp('retry byte',self.n,str(ex));time.sleep(2+2*step)
  raise RuntimeError
def entries(f):
 # Read complete Swiss-Prot entries from an incremental gzip stream.
 buf=b''
 while True:
  chunk=f.read(1048576)
  if not chunk:break
  pieces=(buf+chunk).split(b'\n//\n');buf=pieces.pop()
  for entry in pieces:
   first=entry[:88].split(b'\n')[0]
   if not(b'_HUMAN 'in first and b' Reviewed;'in first):continue
   taxon=re.search(br'(?m)^OX   NCBI_TaxID=([0-9]+)\b',entry)
   if not taxon or taxon.group(1)!=b'9606':continue
   yield entry.decode('utf8')
 assert not buf.strip()
def reduce_entry(txt):
 lines=txt.splitlines();tag=lines[0].split()[1]
 acc=[];items=[];sequence=[];state='';dates=[];ft=''
 for line in lines[1:]:
  code=line[:2];text=line[5:].strip()
  if code=='AC':acc.extend(k.strip()for k in text.split(';')if k.strip())
  if code=='DT':dates.append(text)
  if code=='SQ':state='sequence'
  if code=='  'and state=='sequence':sequence.append(line.strip().replace(' ',''))
  if code=='CC':
   if text.startswith('-!-'):state=text[4:].split(':')[0]
   if state in ('CATALYTIC ACTIVITY','COFACTOR','FUNCTION','SUBCELLULAR LOCATION','PATHWAY','SIMILARITY'):
    items.append(line)
  if code=='FT':
   if line[5:13].strip():ft=line[5:13].strip()
   if ft in ('BINDING','ACT_SITE','SITE','DOMAIN','REGION','MOTIF'):items.append(line)
  if code=='DR'and text.split(';')[0]in ('GO','Pfam','InterPro','Reactome','EC','Gene3D','PANTHER','BRENDA'):items.append(line)
  if code in ('DE','KW','PE'):items.append(line)
 seq=''.join(sequence)
 assert len(seq)==int(lines[0].split()[-2])and len(dates)==3 and len(acc)>0
 assert all(int(t.split(',')[0][-4:])<=2023 for t in dates)
 return dict(tag=tag,acc=acc,dates=dates,length=len(seq),sequence_sha256=hashlib.sha256(seq.encode('ascii')).hexdigest(),
    annotations='\n'.join(items),entry_sha256=hashlib.sha256(txt.encode('utf8')).hexdigest())
def swiss():
 info=STORE/'swiss.json';dest=STORE/'human2023.jsonl.gz';tmp=dest.with_suffix('.stage')
 if info.exists():
  assert sha(dest)==json.loads(info.read_text('utf8'))['sha256'];return
 with url.urlopen(U+'RELEASE.metalink',timeout=25)as fp:doc=fp.read()
 fields=xml.fromstring(doc)
 selected=[el for el in fields.iter()if el.get('name')==ARCHIVE];assert len(selected)==1
 check=[v.text for v in selected[0].iter()if v.get('type')=='md5']
 assert check==[MD]
 assert any(el.text==str(N)for el in selected[0].iter())
 (STORE/'RELEASE.metalink').write_bytes(doc)
 stream=Archive();seen=set()
 with tarfile.open(fileobj=stream,mode='r|gz',bufsize=524288)as tar:
  f=tar.next();assert f.name=='uniprot_sprot.dat.gz'
  with gzip.GzipFile(fileobj=tar.extractfile(f))as source,tmp.open('wb')as out,stream_to(out)as dst:
   for entry in entries(source):
    row=reduce_entry(entry);assert row['acc'][0]not in seen
    seen.add(row['acc'][0]);dst.write(json.dumps(row,sort_keys=True,ensure_ascii=False).encode('utf8')+b'\n')
    if len(seen)%4000==0:stamp('reviewed human',len(seen))
 stamp('human-only extract complete',len(seen))
 assert 19500<len(seen)<21000
 # Finish the byte verification of the compressed archive, without reading
 # further tar members or writing the parent archive to persistent storage.
 while stream.read(1048576):pass
 assert stream.n==N and stream.h.hexdigest()==MD
 tmp.replace(dest)
 write(info,dict(url=U+ARCHIVE,release='2023_05',metalink=U+'RELEASE.metalink',medata=stream.meta,
    archive_bytes=N,md5=MD,archive_sha256=stream.s.hexdigest(),reviewed_human=len(seen),
    file=dest.name,sha256=sha(dest),version=sha(Path(__file__)),finished=now()))
 stamp('complete',len(seen),sha(dest))
def chebi():
 dest=STORE/'chebi227.tsv.gz';info=STORE/'chebi.json';tmp=dest.with_suffix('.stage')
 if info.exists():
  assert sha(dest)==json.loads(info.read_text('utf8'))['sha256'];return
 src=C+'chebiId_inchi.tsv';h=hashlib.sha256();count=0;size=0
 with url.urlopen(src,timeout=40)as f,tmp.open('wb')as out,stream_to(out)as dst:
  meta=dict(etag=f.getheader('ETag'),modified=f.getheader('Last-Modified'))
  for line in f:
   h.update(line);size+=len(line);count+=1
   if count==1:assert line.strip()==b'CHEBI_ID\tInChI'
   dst.write(line)
  assert int(f.getheader('Content-Length'))==size==29622292
 tmp.replace(dest)
 write(info,dict(url=src,release='rel227',meta=meta,source_sha256=h.hexdigest(),size=size,rows=count-1,file=dest.name,
       sha256=sha(dest),version=sha(Path(__file__)),finished=now()))
 stamp('complete',count-1,sha(dest))
if __name__=='__main__':
 STORE.mkdir(exist_ok=True,parents=True)
 {'swiss':swiss,'chebi':chebi}[sys.argv[1]]()
