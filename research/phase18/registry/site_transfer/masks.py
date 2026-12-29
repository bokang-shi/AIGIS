"""Receptor and Pfam held structural registrations under ligand and paper embargoes."""
from source import *
import re
FAMILIES=('protein','pfam')
BANKS=tuple(f'{k}{j}'for k in FAMILIES for j in range(5))+('dated','released')
def ids(row):
 p=str(row.get('pmid')or'').strip();d=str(row.get('doi')or'').strip().lower()
 out=set()
 if p.isdigit()and int(p)>0:out.add('P'+str(int(p)))
 d=re.sub(r'^(?:doi:|https?://(?:dx\.)?doi\.org/)','',d)
 if re.fullmatch(r'10\.\d{4,9}/\S+',d):out.add('D'+d)
 return out
def citations(v,all_sites):
 data=list(tsv(OUT/'papers.tsv'));papers={z['pdb'].lower():z for z in data}
 assert len(papers)==len(data)==12379
 same=collections.defaultdict(set);direct={};other={};dates={}
 for key,z in papers.items():
  assert z['release']<='2023-12-31'
  direct[key]=ids(z)
  other[key]=set().union(*(ids(v0)for v0 in json.loads(z['other'])))
  dates[key]=bool(direct[key])and 1900<=int(z['year']or 0)<=2023
  for r in direct[key]:same[r].update(direct[key])
 changed=True
 while changed:
  changed=False
  for a in same:
   joined=set().union(*(same[k]for k in same[a]))
   if len(joined)>len(same[a]):same[a]=joined;changed=True
 def aliases(xs):return set().union(*(same.get(k,{k})for k in xs))
 primary=[];all_citations=[];known=[]
 for assigned in all_sites:
  assert assigned
  primary.append(aliases(set().union(*(direct[k]for k in assigned))))
  all_citations.append(aliases(set().union(*(other[k]for k in assigned))))
  known.append(all(dates[k]for k in assigned))
 return primary,all_citations,np.array(known)
def raw_groups(z,p):
 rows=z['recipient'];m=z['entity'];idx=z['idx']
 match={int(k):i for i,k in enumerate(idx)}
 structures=[set()for _ in rows]
 for j,u in enumerate(tsv(RECORD)):
  pos=match.get(int(p['event'][j]))
  if pos is not None:structures[pos].add(u['pdb'].lower())
 assert set().union(*structures)and all(len(x)for x in structures)
 b=read(BANK,'neutral','original','scaffold','fp')
 keys=[{str(b['neutral'][k][:14]),str(b['original'][k][:14])}for k in m]
 assert all(all(re.fullmatch('[A-Z]{14}',s)for s in x)for x in keys)
 primary,all_citations,known=citations(z,structures)
 features=[]
 for j in range(5):
  fp=b['fp'][:,j]
  values=np.asarray([hashlib.sha256(k).hexdigest()if k.any()else''for k in fp])
  features.append(values[m])
 return NS(keys=keys,fp=features,scaffold=b['scaffold'][m],pdb=structures,primary=primary,all=all_citations,known=known)
def assignment(t):
 group,inv,count=np.unique(t,return_inverse=True,return_counts=True);inv=inv.ravel()
 r=np.random.default_rng(438057);tie=r.permutation(len(group))
 order=np.lexsort((tie,-count));load0=np.zeros(5,'i4');tag=np.empty(len(group),'i4')
 for j in order:
  fold=int(load0.argmin());tag[j]=fold;load0[fold]+=count[j]
 x=tag[inv];assert np.bincount(x).ptp()<10 if hasattr(np.bincount(x),'ptp')else np.ptp(np.bincount(x))<10
 return x
def denied(vector,test):
 held=set().union(*(vector[k]for k in np.flatnonzero(test)))
 return np.fromiter((bool(held&v)for v in vector),bool,len(vector))
def ordinary(vector,test):
 return np.isin(vector,np.unique(vector[test&(vector!='')]))
def main():
 q=OUT/'sites.npz';e=OUT/'segments.npz';p=V/'qualification.npz';pub=OUT/'papers.tsv'
 for item in (q,e,pub):check(item)
 assert sha(p)==load(V/'screen.json')['files'][p.name]and sha(BANK)==PINS[BANK]and sha(RECORD)==PINS[RECORD]
 z=read(q);valid=read(e,'eligible')['eligible'];h=read(p,'event','recipient','entity','fold','train')
 x=axis();i=z['idx'];t=z['recipient'];m=z['entity'];sequence=x.seq_group[t]
 assert np.array_equal(t,h['recipient'][i])and np.array_equal(m,h['entity'][i])
 a=raw_groups(z,h)
 fold=assignment(sequence);family=h['fold'][i]
 training=[];tests=[];records=[]
 for name in BANKS:
  if name in('released','dated'):
   test=np.zeros(len(t),bool);eligible=valid.copy();base=valid.copy()
  else:
   j=int(name[-1]);test=(family==j)if name.startswith('pfam')else(fold==j)
   base=h['train'][j,i]if name.startswith('pfam')else ~test
   eligible=valid&base
  veto={'exact_sequence':np.isin(sequence,sequence[test]),'entity':np.isin(m,m[test]),'raw_or_neutral':denied(a.keys,test),
        'scaffold':ordinary(a.scaffold,test),'pdb':denied(a.pdb,test),'paper':denied(a.primary,test)}
  veto.update({f'fingerprint_{j}':ordinary(k,test)for j,k in enumerate(a.fp)})
  released=eligible&~np.logical_or.reduce(list(veto.values()))
  tr=released&(a.known if name!='released'else True)
  assert not np.any(tr&test)and not np.isin(sequence[test],sequence[tr]).any()
  assert not np.isin(t[tr],t[test]).any()and not np.isin(m[tr],m[test]).any()
  for key,k in veto.items():assert not k[tr].any(),key
  assert tr.sum()>500
  if name.startswith('pfam'):assert (tr<=h['train'][j,i]).all()
  # Secondary references are documented separately. They include common
  # background papers and do not define the primary citation split.
  secondary=denied(a.all,test)
  valid_targets=np.unique(t[tr]);held=np.unique(t[test])
  records.append(dict(name=name,test_pairs=int(test.sum()),resolved_test=int((test&a.known).sum()),
    held_receptors=len(held),training_pairs=int(tr.sum()),training_receptors=len(valid_targets),
    training_entities=len(np.unique(m[tr])),shared_candidates=int(released.sum()),
    unresolved_or_later=int((released&~a.known).sum()),any_reference_overlap=int(secondary[tr].sum()),
    **{'excluded_'+k:int((eligible&v).sum())for k,v in veto.items()}))
  training.append(tr);tests.append(test)
 training=np.stack(training);tests=np.stack(tests)
 assert np.all(tests[:5].sum(0)==1)and np.all(tests[5:10].sum(0)==1)
 path=OUT/'masks.npz';save(path,axis=AX,names=BANKS,train=training,test=tests,index=i,entity=m,recipient=t,
   dated=a.known,eligible=valid,protein=fold,family=family)
 log=path.with_suffix('.tsv');table(log,records)
 src=[q,e,pub,p,BANK,RECORD,V/'screen.json',F/'axis.npz',HERE/'masks.py',HERE/'source.py',*[v.with_suffix('.json')for v in (q,e,pub)]]
 dump(path.with_suffix('.json'),dict(axis=AX,digest=sha(path),sources=files(src),outputs=files([log]),counts=records,
    design='Historical release, usable contact anchor, agreement of all primary registrations, known primary paper in 2023 or earlier. Everyone in each test fold stays in the denominator. Hold out exact sequence, receptor, PDB entry, primary PMID or DOI, raw and neutral identity, any equal nonempty fingerprint view, and nonempty scaffold. Secondary citations are described, not purged.'))
 for r in records:print(*[r[k]for k in ('name','test_pairs','resolved_test','training_pairs','training_receptors','training_entities')])
if __name__=='__main__':main()

