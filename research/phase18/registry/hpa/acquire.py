"""Cache selected archived HPA releases, restricted to public human atlas data."""
from pathlib import Path
import re,io,sys,hashlib,gzip,json,zipfile,os,time,shutil,requests
from datetime import datetime,timezone
HOME=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25/registry/hpa'
SOURCES=HOME/'archive'
PLAN={'2014_01':('13.0','2014-11-06'),'2015_12':('14.0','2015-10-16'),'2017_12':('17.0','2017-08-17'),
 '2019_11':('18.1','2018-11-15'),'2021_04':('20.1','2021-02-24'),'2023_05':('23.0','2023-06-19')}
OFFICIAL='https://www.proteinatlas.org/about/'
HEAD={'User-Agent':'AIGIS-academic-research/1.0 (historical human context analysis)'}
def check(x,s='HPA guard'):
 if not x:raise ValueError(s)
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def room(extra=0):
 check(shutil.disk_usage(HOME).free-extra>=4.57*2**30,'local quota floor')
 current=sum(p.stat().st_size for p in HOME.rglob('*')if p.is_file())
 check(current+extra<288*2**20,'private output budget')
def metadata(p,x):
 if p.exists():
  check(json.loads(p.read_bytes())==x)
  return
 temp=p.with_suffix('.tmp')
 temp.write_text(json.dumps(x,indent=1,sort_keys=True,ensure_ascii=True)+'\n',encoding='utf-8')
 temp.replace(p)
def content(url,cap=64*2**20):
 check(re.fullmatch('https://(www|v[0-9]+)[.]proteinatlas[.]org/.*',url) is not None)
 for j in range(3):
  time.sleep(1.25+j)
  try:
   with requests.get(url,headers=HEAD,allow_redirects=False,timeout=(14,55),stream=True)as r:
    check(r.status_code==200 and r.url==url,str((url,r.status_code)))
    check(int(r.headers.get('Content-Length',0))<=cap)
    buf=io.BytesIO()
    for part in r.iter_content(512*1024):
     buf.write(part)
     check(buf.tell()<=cap)
    dat=buf.getvalue()
    return dat,dict(url=url,acquired=datetime.now(timezone.utc).isoformat(),size=len(dat),
       sha256=hashlib.sha256(dat).hexdigest(),modified=r.headers.get('Last-Modified'),etag=r.headers.get('ETag'))
  except (RuntimeError,requests.RequestException)as err:
   if j==2:raise
   print('retry',j+1,type(err).__name__)
def notices():
 evidence=SOURCES/'provenance.json'
 if evidence.exists():return json.loads(evidence.read_bytes())
 raw,source=content(OFFICIAL+'releases',5*2**20)
 s=re.sub(r'\s+',' ',re.sub(r'<[^>]*>',' ',raw.decode('utf8')))
 timing={v:d.replace('.','-')for v,d in re.findall(r'Protein Atlas version\s+([\d.]+)[^:]{1,60}:\s*(\d{4}\.\d{2}\.\d{2})',s)}
 for k,(v,date)in PLAN.items():check(timing[v]==date and date<=k[:4]+'-12-31',k)
 raw,lic=content(OFFICIAL+'licence',5*2**20)
 check('Creative Commons Attribution 4.0' in raw.decode('utf8'))
 record=dict(release_history=source,metadata=lic,history={v:timing[v]for v,d in PLAN.values()},
    licence='Human Protein Atlas, CC BY 4.0 for copyrightable database components. Third-party rights may differ. Research analysis of public human expression and compartment summaries only. Direct source URLs below.')
 metadata(evidence,record)
 return record
def receive(k,file=None):
 v,date=PLAN[k];prefix='https://v'+v.split('.')[0]+'.proteinatlas.org'
 if file is None:file='proteinatlas.tab.gz'if int(v[:2])<17 else 'proteinatlas.tsv.zip'
 check(file in ('proteinatlas.tab.gz','proteinatlas.tsv.zip','rna_tissue_hpa.tsv.zip','rna_single_cell_type.tsv.zip','subcellular_location.tsv.zip','normal_tissue.tsv.zip'))
 info=prefix+('/about/download' if k=='2023_05'else '/')
 target=SOURCES/(k+'_'+file)
 rec=SOURCES/(target.name+'.json')
 if rec.exists():
  h=json.loads(rec.read_bytes());check(sha(target)==h['data']['sha256']);return h
 page,pageinfo=content(info,4*2**20)
 part='/download/'+file
 check(part in page.decode('utf8')and v in page.decode('utf8'),part)
 raw,h=content(prefix+part)
 if file.endswith('zip'):
  with zipfile.ZipFile(io.BytesIO(raw))as f:
   check(f.testzip()is None)
   names=[i for i in f.namelist()if i.endswith('.tsv')]
   check(len(names)==1)
   z=f.getinfo(names[0]);internal=tuple(z.date_time)
   with f.open(z)as src:header=src.readline().decode('utf-8-sig').rstrip()
   unzipped=z.file_size
 else:
  with gzip.GzipFile(fileobj=io.BytesIO(raw))as src:
   header=src.readline().decode('utf-8-sig').rstrip()
   internal=src.mtime;unzipped=len(header)+1
   for line in src:unzipped+=len(line)
 check('\t'in header and 'Gene'in header,header[:35])
 entry=dict(cut=k,release=v,release_date=date,page=pageinfo,data=h,source=file,
    header=header.split('\t'),archive_clock=internal,uncompressed=unzipped)
 room(len(raw)+16384)
 if target.exists():check(sha(target)==h['sha256'])
 else:
  temp=target.with_suffix('.part')
  temp.write_bytes(raw)
  check(sha(temp)==h['sha256']);temp.replace(target)
 metadata(rec,entry)
 return entry
def main():
 SOURCES.mkdir(parents=True,exist_ok=True)
 notices()
 for k in PLAN:
  try:
   h=receive(k);print(k,h['release'],h['data']['size'],h['archive_clock'],h['header'][:8],flush=True)
  except Exception as e:print('FAILED',k,type(e).__name__,str(e)[:180],flush=True)
if __name__=='__main__':main()

