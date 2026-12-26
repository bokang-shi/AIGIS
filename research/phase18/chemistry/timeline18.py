"""Reconstruct the annotation histories used to learn first experimental support.

Stream the original Swiss-Prot archives without storing a parent tarball.
Retain reviewed human metadata and structured, historical annotations only.
The first 2023 checked extract is reused for its original features. The new
pass adds historical PDB and publication counts not present in that extract.
"""
import archive18 as arc
from archive18 import ROOT,entries,reduce_entry,Archive,stream_to,stamp,sha,write,now
from pathlib import Path
import gzip,tarfile,sys,os,hashlib,xml.etree.ElementTree as xml
import json,shutil,urllib.request as url,re,time
RELEASES={
 '2021_04':(1519035922,'bd2b1b6b0a0027f674017fe5b41fadcb'),
 '2019_11':(1436227816,'6bae215755f448bba733b9141a69b592'),
 '2017_12':(1370110225,'fc524a435a3e9f38ba263abf31322b28'),
 '2015_12':(1486467882,'8c96edf4e32a7fde3024417e5e2d7490'),
 '2014_01':(1362969850,'b67f847d4a02cb897692a32014a0fa50'),
 '2012_01':(1288925674,'4cfe64421e32723abef2fdf8ae4beb8d'),
 '2010_01':(1169497563,'7b8cef271aeeaa8eaec8ab9df3fc0c21'),
 '2023_05':(1609024157,'6e3c6b8ed55cddd93813a794c97d4b20')}
DIR=ROOT/'chemistry/timeline'
def extra(txt):
 r=reduce_entry(txt)
 pdb=[];ref=0;lit=0;years=[];links={}
 for row in txt.splitlines():
  code=row[:2];item=row[5:]
  if code=='DR':
   kind=item.split(';')[0]
   if kind=='PDB':pdb.append(item.split(';')[1].strip())
   if kind in ['PDB','BRENDA','DrugBank','ChEMBL','Reactome','STRING','GO','BindingDB','BioGRID','IntAct','PDBsum','InterPro','PROSITE','Pfam','PharmGKB','Gene3D','GeneID','MIM','DisGeNET']:
    links[kind]=links.get(kind,0)+1
  if code=='RN':ref+=1
  if code=='RX':lit+=int('PubMed='in row)
  if code=='RL':years.extend(int(v)for v in re.findall(r'\(((?:19|20)\d\d)\)',row))
 r.update(references=ref,pubmed=lit,pubyears=years,pdb=sorted(set(pdb)),links=links)
 return r
def run(v):
 out=DIR/v;out.mkdir(exist_ok=True,parents=True)
 src='https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-'+v+'/knowledgebase/'
 arc.U=src;arc.ARCHIVE='uniprot_sprot-only'+v+'.tar.gz';arc.N,arc.MD=RELEASES[v]
 info=out/'registry.json';dest=out/'human.jsonl.gz';tmp=out/'human.pending'
 if info.is_file():
  assert sha(dest)==json.loads(info.read_text('utf8'))['sha256'];return
 if shutil.disk_usage(out).free<5*2**30:raise OSError('preserve workstation storage')
 with url.urlopen(src+'RELEASE.metalink',timeout=32)as f:doc=f.read()
 data=xml.fromstring(doc)
 [meta]=[el for el in data.iter()if el.get('name')==arc.ARCHIVE]
 assert [x.text for x in meta.iter()if x.get('type')=='md5']==[arc.MD]
 assert any(x.text==str(arc.N)for x in meta.iter())
 (out/'RELEASE.metalink').write_bytes(doc)
 stream=Archive();seen=set();stamp('start',v)
 with tarfile.open(fileobj=stream,mode='r|gz',bufsize=524288)as tar:
  member=tar.next();assert member.name=='uniprot_sprot.dat.gz'
  with gzip.GzipFile(fileobj=tar.extractfile(member))as source,tmp.open('wb')as raw,stream_to(raw)as dst:
   for e in entries(source):
    data=extra(e);key=data['acc'][0];assert key not in seen
    assert all(int(t.split(',')[0][-4:])<=int(v[:4])for t in data['dates'])
    seen.add(key)
    dst.write(json.dumps(data,sort_keys=True,ensure_ascii=False).encode('utf8')+b'\n')
    if len(seen)%5000==0:stamp(v,len(seen))
 assert 16500<=len(seen)<=21500
 while stream.read(1048576):pass
 assert stream.n==arc.N and stream.h.hexdigest()==arc.MD
 if v=='2023_05':
  prev=ROOT/'chemistry/nov2023/swiss.json';x=json.loads(prev.read_text('utf8'))
  assert x['archive_sha256']==stream.s.hexdigest()and len(seen)==x['reviewed_human']
 tmp.replace(dest)
 write(info,dict(url=src+arc.ARCHIVE,release=v,metalink=src+'RELEASE.metalink',metadata=stream.meta,
    bytes=arc.N,md5=arc.MD,archive_sha256=stream.s.hexdigest(),reviewed_human=len(seen),file=dest.name,
    sha256=sha(dest),scripts=[sha(Path(__file__)),sha(Path(arc.__file__))],finished=now()))
 stamp('verified',v,len(seen),sha(dest))
if __name__=='__main__':
 failed=[]
 for v in sys.argv[1:]or RELEASES:
  try:run(v)
  except Exception as e:
   import traceback
   traceback.print_exc();stamp('failed',v,str(e));failed.append(v)
 if failed:raise RuntimeError(failed)
