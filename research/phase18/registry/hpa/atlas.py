"""Exact historical identifiers and measured HPA attributes only."""
from pathlib import Path
import sys,os,re,hashlib,gzip,datetime
from collections import Counter,defaultdict
HERE_HPA=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE_HPA.parent/'allocation'))
from registered import *
import acquire as raw
import pandas as pd
H=raw.HOME
SP=raw.SOURCES
WHEN=tuple(raw.PLAN)
HIST=WHEN[:-1]
TEST=WHEN[2:-1]
AXIS_FILE='e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad'
TIME_SHA='7aec40f924c876a6b463f866d8ac858b739fdbf9b702e8d85ba2cd590cc215ea'
TIME=HERE_HPA.parent.parent/'engine/time_inputs18.json'
TIMELINE='f0ad0af282782d498f7550987a02775a29c15eeefdcf6179d69f2aa4ba21258f'
QUARANTINE='2023_05_proteinatlas.tsv.zip'
def moment(date):
 check(date in WHEN)
 h=item(pin(TIME,TIME_SHA))[date]
 journal=BASE/'publication/journal'/('time_feature_'+date+'.json')
 j=item(pin(journal,h))
 check(j['axis']==AX and j['guard']==GUARD and j['bank']==TRAIN and j['dated']==TIMELINE)
 [(name,digest0)]=j['files'].items()
 p=pin(BASE/name.replace(chr(92),'/'),digest0)
 return p,dict(manifest=h,source=digest0,registry=j['metadata'])
def get_axis():
 return NS(**load(pin(REG/'full/axis.npz',AXIS_FILE),'acc','seq_sha256','axis_sha256','seq_group'))
def archive(date,code,receipts):
 path=SP/(code+'_'+('proteinatlas.tab.gz'if code<'2016'else 'proteinatlas.tsv.zip'))if '.'not in code else SP/code
 check(path.name!=QUARANTINE and date in WHEN)
 stamp=path.with_name(path.name+'.json')
 r=item(stamp)
 pin(path,r['data']['sha256'])
 clock=r['archive_clock']
 if isinstance(clock,list):ts=datetime.date(*clock[:3])
 else:ts=datetime.datetime.fromtimestamp(clock,tz=datetime.timezone.utc).date()
 check(r['cut']==date and ts.year<=int(date[:4])and r['release_date']<=date[:4]+'-12-31',path.name)
 check(r['data']['url'].startswith('https://v'+r['release'].split('.')[0]+'.proteinatlas.org/download/'))
 receipts[path.name]=dict(receipt=sha(stamp),sha256=r['data']['sha256'],clock=ts.isoformat(),release=r['release'],
    published=r['release_date'],url=r['data']['url'])
 return path
def map_records(date,m,axis,live,source):
 # Older HPA tables provide only the Ensembl gene. Permit a unique historical
 # DR mapping in both directions, and never infer this crosswalk by present-day symbol.
 genes=m['Ensembl'].to_numpy();lookup={v:i for i,v in enumerate(axis.acc)}
 check(len(set(genes))==len(genes)and all(re.fullmatch(r'ENSG[0-9]{11}',k)for k in genes))
 mode='HPA UniProt accession'
 uids={}
 if date<'2020':
  meta=H/(date+'_ids.json')
  registry=BASE/'chemistry/timeline'/date/'registry.json'
  ids=H/(date+'_ids.json.gz')
  info=item(meta);pin(ids,info['digest'])
  check(info['registry']==sha(registry)and info['release']==date and info['code']==sha(HERE_HPA/'crosswalk.py'))
  source['crosswalk']=dict(digest=info['digest'],stamp=sha(meta),registry=sha(registry))
  data=json.loads(gzip.decompress(ids.read_bytes()))
  owner=defaultdict(list)
  for key,v in data.items():
   for ens in v['ens']:owner[ens].append(key)
  for gene,candidates in owner.items():
   if len(candidates)!=1:continue
   uid=candidates[0]
   if len(data[uid]['ens'])!=1 or uid not in lookup:continue
   if data[uid]['seq']!=axis.seq_sha256[lookup[uid]]:continue
   uids[gene]=uid
  mode='historical DR Ensembl unique in both directions'
 else:
  by_key=m['Uniprot'].to_numpy()
  seen=Counter(k for row in by_key for k in set(re.findall(r'\b[A-Z][A-Z0-9]{5,9}\b',row)))
  for ens,k in zip(genes,by_key):
   if k in lookup and seen[k]==1:uids[ens]=k
 rows=np.array([lookup.get(uids.get(e,''),-1)for e in genes],dtype='i4')
 selected=(rows>=0)&live[rows.clip(0)]
 records=np.flatnonzero(selected)
 address=rows[selected]
 check(len(np.unique(address))==len(address)and len(address)>12000 and live[address].all())
 mapping=np.full(N,-1,'i4');mapping[address]=records
 source['identity']=dict(method=mode,records=len(genes),unique_current=int((rows>=0).sum()),exact_historical=len(address))
 return mapping
def location(name):
 v=name.lower().strip()
 v=re.sub(r'^cytoskeleton \((.+)\)$',r'\1',v)
 return {'nucleus but not nucleoli':'nucleoplasm','nucleus':'nucleoplasm','cytoplasm':'cytosol',
     'focal adhesions':'focal adhesion sites','microtubule plus end':'microtubule ends'}.get(v,v)
def tissue(name):
 s=re.sub(r'\s+\d+$','',name.lower().strip())
 if s in ('colon','duodenum','rectum','small intestine'):return 'intestine'
 if s in ('lymph node','tonsil','spleen','appendix'):return 'lymphoid tissue'
 if s in ('cerebral cortex','cerebellum','hippocampus','caudate'):return 'brain'
 return s
def markers(d):
 s=next(k for k in d if re.fullmatch('RNA (TS (FPKM|TPM)|tissue specific (NX|nTPM))',k))
 level=d[s].to_numpy()
 names=Counter();loc=Counter();tmap=[];lmap=[]
 for j,(value,compart) in enumerate(zip(level,d['Subcellular location'].to_numpy())):
  terms={}
  for key,v in re.findall(r'([^:;,]+):\s*([.0-9]+)',value):
   k=tissue(key);terms[k]=max(float(v),terms.get(k,0.))
  if value:check(len(terms)>0,(s,value))
  names.update(terms.keys());tmap.append(terms)
  ids=set(location(x)for x in re.split(r'[,;]|<br>',compart)if x.strip())
  loc.update(ids);lmap.append(ids)
 def matrix(vocab,rows):
  labels=sorted(vocab);idx={k:i for i,k in enumerate(labels)}
  a=np.zeros((N,len(labels)),'f')
  for j,row in enumerate(rows):
   for k in row:a[j,idx[k]]=1. if isinstance(row,set)else np.log1p(row[k])
  return np.array(labels),a
 tl,t=matrix(names,tmap);ll,l=matrix(loc,lmap)
 quality=d['Reliability (IF)'].str.lower().to_numpy()
 confidence=np.where(np.isin(quality,['non-supportive','uncertain']),.35,1.).astype('f')
 level=d['RNA tissue category'if 'RNA tissue category'in d else 'RNA tissue specificity'].str.lower().to_numpy()
 known=d['Ensembl']!=''
 flags=dict(mapped=known.to_numpy(),expression=level!='',undetected=level=='not detected',
    broad=np.isin(level,['expressed in all','mixed','low tissue specificity']),
    tissue_enhanced=level=='tissue enhanced',tissue_enriched=level=='tissue enriched',
    group_enriched=level=='group enriched',localized=(l>0).any(1),trusted=(l>0).any(1)&(confidence==1),
    tissue_count=np.log1p((t>0).sum(1)),location_count=np.log1p(l.sum(1)),marker_peak=t.max(1))
 attrs=np.column_stack(list(flags.values())).astype('f')
 check((attrs[~known]==0).all())
 return dict(tissue=t.astype('f2'),compartment=l.astype('u1'),tissue_names=tl,compartment_names=ll,
    confidence=confidence,attributes=attrs,attribute_names=np.asarray(list(flags)))
def expression(d,date,source):
 products={}
 if date<'2020':return products
 def matrix(key,prefix,src):
  if date=='2021_04':
   cols=[c for c in d if c.startswith(prefix)]
   arr=d[cols].replace('',np.nan).astype('f').to_numpy()
   names=np.array([v[len(prefix):].split(' [')[0]for v in cols])
  else:
   path=archive(date,'2022_12_'+src+'.tsv.zip',source)
   b=pd.read_table(path,usecols=[0,2,3],keep_default_na=False)
   gene,label,value=b.columns
   check(gene=='Gene'and value=='nTPM')
   table=b.pivot(index=gene,columns=label,values=value)
   arr=table.reindex(d['Ensembl']).to_numpy('f')
   names=np.array(list(table.columns))
  valid=np.isfinite(arr).all(1)
  check((arr[valid]>=0).all()and valid.sum()>13000 and len(names)>35)
  arr[~valid]=0.
  products[key]=np.log1p(arr).astype('f2');products[key+'_names']=names;products[key+'_valid']=valid
 matrix('tissue_rna','Tissue RNA - ','rna_tissue_consensus')
 matrix('cell_rna','Single Cell Type RNA - ','rna_single_cell_type')
 return products
def build(date,probe=False):
 p,ref=moment(date)
 timeline=load(p,'version','covered','axis','risk')
 axis=get_axis()
 check(str(axis.axis_sha256)==str(timeline['axis'])==AX and str(timeline['version'])==date)
 source=dict(time=ref,inputs={})
 loc=archive(date,date if date!='2023_05'else'2022_12',source['inputs'])
 allow=lambda k:k in ('Ensembl','Uniprot','Subcellular location','Reliability (IF)','RNA tissue specificity','RNA tissue category') or k.startswith(('RNA TS ','RNA tissue specific ','Tissue RNA - ','Single Cell Type RNA - '))
 b=pd.read_table(loc,usecols=allow,keep_default_na=False,dtype=str)
 m=map_records(date,b,axis,timeline['covered'],source)
 d=b.reindex(m).fillna('').reset_index(drop=True)
 check(len(d)==N)
 a=markers(d);a.update(expression(d,date,source['inputs']))
 usable=m>=0
 check(not ((a['compartment'].sum(1)>0)&~usable).any())
 n=timeline['risk']
 count=dict(mapped=int(usable.sum()),eligible=int(usable[n].sum()),measured=int(usable[~n].sum()),
    tissue=int((a['tissue'].sum(1)>0).sum()),compartment=int((a['compartment'].sum(1)>0).sum()))
 for k in ('tissue_rna','cell_rna'):
  if k in a:count[k]=[int(a[k+'_valid'].sum()),a[k].shape[1]]
 if probe:return count
 target=H/(date+'_atlas.npz')
 raw.room(20*2**20)
 save(target,axis=AX,date=date,mapping=m,ensembl=np.asarray(d['Ensembl'].to_list()),**a)
 note(target.with_suffix('.json'),dict(date=date,source=source,stats=count,data=sha(target),
   code=sha(Path(__file__)),plan=sha(HERE_HPA/'PLAN.md'),release=sha(SP/'provenance.json')))
 log(date,count,'peak',status())
def opened(date):
 p=H/(date+'_atlas.npz');info=item(p.with_suffix('.json'))
 check(info['date']==date and info['code']==sha(Path(__file__))and info['plan']==sha(HERE_HPA/'PLAN.md'))
 pin(p,info['data'])
 with np.load(p,allow_pickle=False)as f:r={k:f[k]for k in f.files}
 check(str(r['axis'])==AX and str(r['date'])==date)
 return NS(**r)
if __name__=='__main__':
 for key in sys.argv[1:]or WHEN:build(key)

