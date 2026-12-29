"""Metadata-only writer within the private historical role release."""
from archive import OUTPUT,sha
import json,shutil,pandas as pd
def metadata(name,data):
 path=OUTPUT/name
 if path.exists():assert path.read_bytes()==data,path
 else:
  used=sum(f.stat().st_size for f in OUTPUT.iterdir()if f.is_file())
  if len(data)>110*1024 or used+len(data)>2*2**20 or shutil.disk_usage(OUTPUT).free-len(data)<3.50*2**30:raise RuntimeError((name,len(data),used))
  with path.open('xb')as g:g.write(data)
 return sha(path)
def save(name,content):
 raw=(json.dumps(content,sort_keys=True,indent=1,allow_nan=False,default=lambda x:x.item())+'\n').encode('utf8')
 return metadata(name+'.json',raw)
def table(name,rows):
 x=pd.DataFrame(rows)
 return metadata(name+'.tsv',x.to_csv(sep='\t',lineterminator='\n',float_format='%.11g',index=False).encode())

