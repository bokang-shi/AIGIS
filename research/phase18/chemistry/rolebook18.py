"""Historical human functions, reference chemistry and availability masks.

Use pre-2024 snapshots and an exact sequence plus accession match. Roles of
biochemical participants are annotation evidence, never experimental labels.
Protein names, free text and assay information are excluded from the core.
"""
from pathlib import Path
import csv,sys,os,hashlib,json,gzip,re,collections,io
import numpy as np
ROOT=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'
if os.getenv('RUN'):ROOT=Path(os.environ['RUN'])/'inputs'
D=ROOT/'chemistry/nov2023'
F=ROOT/'registry/full'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
CODES=('ligand','reaction','cofactor')
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def readmeta(name):
 m=json.loads((D/(name+'.json')).read_text('utf8'))
 assert sha(D/m['file'])==m['sha256']
 return m
def collect(lines):
 """Only identifiers and broad counters from the reviewed record."""
 sets=collections.defaultdict(set);cc='';ligand=''
 for row in lines.splitlines():
  typ=row[:2];x=row[5:].strip()
  if typ=='CC':
   if x.startswith('-!-'):cc=x[4:].split(':')[0]
   if cc in ('CATALYTIC ACTIVITY','COFACTOR'):
    role='reaction'if cc=='CATALYTIC ACTIVITY'else 'cofactor'
    sets[role].update(re.findall(r'ChEBI:CHEBI:(\d+)',x))
    sets['rhea'].update(re.findall(r'Rhea:RHEA:(\d+)',x))
  elif typ=='FT':
   if row[5:13].strip():ligand=row[5:13].strip()
   if ligand=='BINDING':
    sets['ligand'].update(re.findall(r'/ligand_id="ChEBI:CHEBI:(\d+)"',x))
  elif typ=='DR':
   fields=x.split('; ')
   if fields[0]in ('Pfam','InterPro','Reactome','Gene3D','PANTHER'):sets[fields[0]].add(fields[1])
   if fields[0]=='GO'and len(fields)>2 and fields[2][0]in 'FPC':
    sets['go_'+fields[2][0]].add(fields[1])
  elif typ=='DE':
   for k in re.findall(r'EC=(\d+\.\d+\.\d+\.\d+)',x):
    sets['ec3'].add(k.rsplit('.',1)[0]);sets['ec4'].add(k)
  elif typ=='KW':
   sets['keyword'].update(u.strip().lower().rstrip('.')for u in x.split(';')if u.strip())
 return sets
def metadata(aa,seq):
 source=readmeta('swiss');assert source['release']=='2023_05'
 assert source['md5']=='6e3c6b8ed55cddd93813a794c97d4b20'and source['archive_bytes']==1609024157
 current={acc:i for i,acc in enumerate(aa)}
 mapped={};different={};alias=set();miss=0;visited=set()
 with gzip.open(D/source['file'],'rt',encoding='utf8')as h:
  for line in h:
   r=json.loads(line);key=r['acc'][0];assert key not in visited;visited.add(key)
   if key not in current:miss+=1;continue
   i=current[key]
   if r['sequence_sha256']!=seq[i]:
    different[i]=r['sequence_sha256'];continue
   assert i not in mapped
   mapped[i]=collect(r['annotations'])
 assert len(visited)==source['reviewed_human']
 print('axis match',len(mapped),'changed sequence',len(different),'archival ID missing',miss,flush=True)
 rows=[];vocab=set()
 for i,a in mapped.items():
  for field,keys in a.items():
   for k in keys:
    if not k:continue
    label=field+':'+k;rows.append((i,label));vocab.add(label)
 tags=sorted(vocab);tagmap={v:i for i,v in enumerate(tags)}
 ij=np.array(sorted((r,tagmap[k])for r,k in rows),'i4')
 keys=list(sorted({v.split(':')[0]for v in tags}))
 rr,cc=ij.T
 groups=np.array([keys.index(k.split(':')[0])for k in tags],'i2')
 stats={k:{'proteins':len(np.unique(rr[groups[cc]==n])),'labels':int((groups==n).sum()),
           'edges':int((groups[cc]==n).sum())}for n,k in enumerate(keys)}
 stats.update(exact=len(mapped),changed=len(different),absent=len(aa)-len(different)-len(mapped),archive_only=miss)
 print('annotation graph',len(tags),len(rows),keys,flush=True)
 return mapped,stats,dict(row=rr,col=cc,groups=groups,group_names=np.array(keys),tags=np.array(tags),
  covered=np.isin(np.arange(len(aa)),list(mapped)),sequence_changed=np.isin(np.arange(len(aa)),list(different)))
def structure_graph(info,aa):
 from rdkit import Chem,rdBase,DataStructs
 from rdkit.Chem.MolStandardize import rdMolStandardize
 from aigis._molecule import fingerprints
 roles=collections.defaultdict(set);wanted=set()
 for i,record in info.items():
  for r,name in enumerate(CODES):
   for code in record.get(name,()):
    k=int(code);wanted.add(k);roles[k].add((i,r))
 chem=readmeta('chebi');assert chem['release']=='rel227'
 expected={};reasons=collections.Counter();uncharger=rdMolStandardize.Uncharger()
 with gzip.open(D/chem['file'],'rt',encoding='ascii')as h:
  for row in csv.DictReader(h,delimiter='\t'):
   code=int(row['CHEBI_ID'])
   if code in wanted:
    if code in expected:assert expected[code]==row['InChI']
    expected[code]=row['InChI']
 entities=[];group={};edge_map=collections.defaultdict(set);ids=[];canonical=[];neutral=[];keys=[]
 with rdBase.BlockLogs():
  for code,value in sorted(expected.items()):
   try:
    mol=Chem.MolFromInchi(value)
    if mol is None:reasons['invalid']+=1;continue
    if len(Chem.GetMolFrags(mol))!=1:reasons['disconnected']+=1;continue
    if not (6<=mol.GetNumHeavyAtoms()<=85)or sum(a.GetAtomicNum()==6 for a in mol.GetAtoms())<3:
     reasons['size']+=1;continue
    if any(a.GetAtomicNum()not in (1,5,6,7,8,9,14,15,16,17,34,35,53)for a in mol.GetAtoms()):reasons['elements']+=1;continue
    n=uncharger.uncharge(Chem.Mol(mol))
    smi=Chem.MolToSmiles(n,isomericSmiles=True);nn=Chem.MolFromSmiles(smi)
    if nn is None:reasons['neutral_roundtrip']+=1;continue
    raw=Chem.MolToInchiKey(mol);neutralized=Chem.MolToInchiKey(nn)
    if not raw or not neutralized:reasons['key']+=1;continue
    fp=np.stack([np.frombuffer(DataStructs.BitVectToBinaryText(x),np.uint8)for x in fingerprints(smi)])
    assert fp.shape==(5,256)and np.any(fp[0])
   except (RuntimeError,ValueError,OverflowError):reasons['parse']+=1;continue
   key=neutralized
   if key in group:
    j=group[key]
    if not np.array_equal(fp,entities[j]):
     # A single InChIKey can cover alternate tautomeric representations.
     # Keep the deterministic lowest numbered reference compound.
     reasons['merged_different_fp']+=1
   else:
    j=group[key]=len(entities);entities.append(fp);canonical.append(smi)
    neutral.append(neutralized);keys.append(raw)
   for edge in roles[code]:edge_map[edge].add(j)
   ids.append((code,j))
 edges=np.array(sorted((i,j,r)for (i,r),values in edge_map.items()for j in values),'i4')
 i,j,r=edges.T
 frequency=np.bincount(j,minlength=len(entities))
 assert (frequency>0).all() and len(entities)==len(group)
 out=dict(recipient=i,entity=j,kind=r,codes=CODES,reference=np.array(ids,'i4'),fp=np.array(entities,'u1'),
  smiles=np.array(canonical),original=np.array(keys),neutral=np.array(neutral),frequency=frequency,
  axis_sha256=AXIS,acc=aa)
 stats=dict(requested=len(wanted),inchi=len(expected),accepted=len(ids),unique=len(group),roles=len(i),
  excludes=dict(reasons),totals={name:dict(proteins=len(np.unique(i[r==k])),chemicals=len(np.unique(j[r==k])),
   edges=int((r==k).sum()))for k,name in enumerate(CODES)},proteins=len(np.unique(i)),rdkit=rdBase.rdkitVersion)
 print('references',stats,flush=True)
 return stats,out
def store(f,**items):
 p=D/f
 if p.is_file():raise FileExistsError(p)
 t=p.with_suffix('.partial')
 with t.open('wb')as w:np.savez_compressed(w,**items)
 with np.load(t,allow_pickle=False)as z:
  for k,v in items.items():assert np.array_equal(z[k],np.asarray(v)),k
 t.replace(p)
 return dict(file=f,sha256=sha(p),bytes=p.stat().st_size)
def main():
 with np.load(F/'axis.npz',allow_pickle=False)as z:
  assert str(z['axis_sha256'])==AXIS
  aa=z['acc'];seq=z['seq_sha256']
 a,r,x=metadata(aa,seq)
 c,y=structure_graph(a,aa)
 assert r['exact']>18500 and c['unique']>=800 and c['proteins']>=1800
 records=[store('annotation23.npz',**x,axis_sha256=AXIS,acc=aa),store('participants23.npz',**y)]
 card=dict(registry=sha(F/'axis.npz'),code=sha(Path(__file__)),sources=[readmeta(k)for k in ('swiss','chebi')],
        outputs=records,annotation=r,chemical=c)
 with (D/'roles.json').open('x',encoding='utf8')as f:json.dump(card,f,sort_keys=True,indent=1)
 print('outputs',records)
if __name__=='__main__':main()
