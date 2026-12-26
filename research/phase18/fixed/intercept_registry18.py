"""Original development transfers, grouped receptor-specific corrections.
Audit document and chemistry membership from pure metadata before any fit.
"""
from prefix_wire18 import *
import gzip,gc
STORE=B/'prefix';SPLIT=STORE/'intercept_role.npz'
ROLE=REPORT/'intercept_role.json'
KEYS=B/'locality/keys.npz';ROSTER0=B/'locality/cohort.npz'
DOC=R/'phase13_2026-12-18/banks/mask_23/records.tsv.gz'
METADATA=DOC.parent/'description.json'
PIN_META={KEYS.name:'476e10cfd3421272be361a8930c88c53da627c8cff4f2f5abefec8e61f574110',
 ROSTER0.name:'519eadc615d4b961b52ae66418b48ee182a9c7c77af19856ba53ee05c1e8eeaf',
 PANEL.name:'f10dd2e5ee75e4e6a2f565808a285bbdbe8112e082e036673ae9eaa8619a79fa',
 DOC.name:'126db7e6e61482d094066af34515b5b482609e71c8794844feac1c1228f16a0f'}
def check_meta(p):
 assert sha(p)==PIN_META[p.name]
 return p
def evidence():
 # No assay, identity of target, measurement direction, candidate or rank field.
 group=read(check_meta(PANEL),'fold','safe','groups')
 prior=read(check_meta(ROSTER0),'group','fold','safe','scaffold','minimum','maximum')
 mol=read(check_meta(KEYS),'group','fold','conn','neutral','radius')
 g=group['groups'];fold=group['fold'];safe=group['safe']
 for source in (mol,prior):
  np.testing.assert_array_equal(g,source['group'])
  np.testing.assert_array_equal(fold,source['fold'])
 np.testing.assert_array_equal(safe,prior['safe'])
 docs={};all_docs=[set()for _ in range(N)]
 source=np.zeros(N,'i4');minimum=np.full(N,10000,'i4');maximum=np.zeros(N,'i4')
 years={};origin={};drug={};row=0
 with gzip.open(check_meta(DOC),'rt',encoding='utf-8')as stream:
  lines=csv.reader(stream,delimiter='\t')
  fields=next(lines);locators=[fields.index(k)for k in ('q','doc','mid','year','origin')]
  for parts in lines:
   q,document,molecule,year,source_name=[parts[i]for i in locators]
   j=int(q);year=int(year);row+=1
   assert 0<=j<N and drug.setdefault(molecule,j)==j
   assert years.setdefault(document,year)==year
   assert origin.setdefault(document,source_name)==source_name
   assert docs.setdefault(document,int(g[j]))==g[j]
   all_docs[j].add(document)
   minimum[j]=min(minimum[j],year);maximum[j]=max(maximum[j],year)
   source[j]|=(1 if source_name=='patent'else 2)
 assert row==32877 and len(drug)==N and np.all(source>0)
 for k,v in [('minimum',minimum),('maximum',maximum)]:np.testing.assert_array_equal(prior[k],v)
 count=np.array(list(map(len,all_docs)),'i4')
 assert count.min()>0 and safe.sum()==N-1
 cross=[]
 for k in range(4):
  train=np.flatnonzero(safe&(fold!=k));held=np.flatnonzero(safe&(fold==k))
  x=set().union(*(all_docs[j]for j in train));z=set().union(*(all_docs[j]for j in held))
  assert not x&z
  pairs={'group':g,'scaffold':prior['scaffold'],'radius':mol['radius'],'conn':mol['conn'],'neutral':mol['neutral']}
  alias={name:int(np.intersect1d(u[train],u[held]).size)for name,u in pairs.items()}
  for left,right in [('conn','neutral'),('neutral','conn')]:
   alias[left+'_'+right]=np.intersect1d(mol[left][train],mol[right][held]).size
  assert not any(alias.values()),alias
  cross.append(dict(fold=k,training=len(train),held=len(held),
    train_documents=len(x),held_documents=len(z),train_groups=len(np.unique(g[train])),
    held_groups=len(np.unique(g[held])),common_documents=0,common_aliases=alias,
    digest_train=digest(train),digest_held=digest(held)))
 return dict(group=g,fold=fold,safe=safe,documents=count,minimum=minimum,maximum=maximum,kind=source),cross,len(docs)
def registry():
 z,notes,nd=evidence()
 if SPLIT.exists():
  previous=read(SPLIT)
  for name,v in z.items():np.testing.assert_array_equal(v,previous[name])
 else:compressed(SPLIT,**z)
 done(ROLE.stem,[SPLIT],script=sha(Path(__file__)),proof=PIN_META,eligible=int(z['safe'].sum()),
  studies=int(nd),single=int((z['documents']==1).sum()),groups=np.unique(z['group']).size,folds=notes,
  scope='Retrospective original split. No assay names, target choices or outcome fields used. Disjoint registered documents, no grant-family resolution.')
 log(nd,'documents',int((z['documents']==1).sum()),'single-document queries',[(d['held_documents'],d['held_groups'])for d in notes])
def metadata():
 rec=json.loads(ROLE.read_text())
 assert rec['script']==sha(Path(__file__))and rec['proof']==PIN_META and rec['files'][SPLIT.name]==sha(SPLIT)
 assert all(not item['common_documents']and not any(item['common_aliases'].values())for item in rec['folds'])
 return read(SPLIT)
if __name__=='__main__':registry()
