"""Retrieve the pinned research model and offline wheels without installing into the primary environment."""
from pathlib import Path
import hashlib,json,os,sys,urllib.request as http,zipfile,shutil
ROOT=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'/'crossed/tab'
CHECKPOINT='tabicl-classifier-v2-20260212.ckpt'
REVISION='4dcd344ece2c00be9e831fdd35bed57b5ad83e19'
WHEELS={'tabicl':('2.2.1','e90d979c5e4e93848d48ebe42fcdf77181617a57c56c1ac18b92bd81aa734f0f'),
 'einops':('0.8.2','54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193'),
 'psutil':('7.2.2','076a2d2f923fd4821644f5ba89f059523da90dc9014e85f8e45a5774ca5bc6f9')}
MODEL_SHA='bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
def sha(f):
 with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def copy(url,name,digest):
 dest=ROOT/name
 if not dest.is_file():
  tmp=dest.with_suffix('.tmp')
  with http.urlopen(url,timeout=80)as r,tmp.open('wb')as out:shutil.copyfileobj(r,out,1048576)
  assert sha(tmp)==digest
  tmp.replace(dest)
 assert sha(dest)==digest
 print(name,digest,flush=True)
 return dest
def main():
 ROOT.mkdir(parents=True,exist_ok=True)
 doc={}
 for item,(version,digest)in WHEELS.items():
  url='https://pypi.org/pypi/'+item+'/'+version+'/json'
  with http.urlopen(url,timeout=35)as f:data=json.load(f)
  [record]=[r for r in data['urls']if r['digests']['sha256']==digest]
  path=copy(record['url'],record['filename'],digest)
  with zipfile.ZipFile(path)as zipfile1:
   assert zipfile1.testzip()is None
   if item!='psutil':
    for s in zipfile1.namelist():assert (ROOT/'py'/s).resolve().is_relative_to((ROOT/'py').resolve())
    zipfile1.extractall(ROOT/'py')
  doc[path.name]={'sha256':digest,'url':record['url'],'bytes':path.stat().st_size}
 url='https://huggingface.co/jingang/TabICL/resolve/'+REVISION+'/'+CHECKPOINT
 path=copy(url,CHECKPOINT,MODEL_SHA)
 assert path.stat().st_size==110368038
 doc[CHECKPOINT]={'sha256':MODEL_SHA,'bytes':path.stat().st_size,'url':url}
 text=json.dumps(doc,indent=1,sort_keys=True)+'\n'
 dest=ROOT/'pinned.json'
 if dest.exists():assert dest.read_text()==text
 else:dest.write_text(text,encoding='utf8',newline='\n')
 print('Pins',sha(dest))
if __name__=='__main__':main()
