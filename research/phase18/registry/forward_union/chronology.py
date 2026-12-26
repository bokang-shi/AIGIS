"""2024-only historical calibration roster. No outcomes are read by this module."""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib,sys,os,time,json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
CODE=Path(__file__).resolve().parent
OLDER=CODE.parent/'union_place';PROJECT=CODE.parent.parent
sys.path.insert(0,str(OLDER))
from union_input import c,index,config,OUT as HISTORY,REG,ROOT,REAL,PKG,AX,ALIGNED,PRESS,PANELS,protected
A=ROOT;E=ROOT/'evaluation';OUT=REG/'forward_union'
OUT.mkdir(exist_ok=True)
RELEASE='d1d360456306ff991fc3d96d545e4bc935a57cfc0e9a2606f70d316b98d0565c'
INPUT='939f338add5068bb915730487a5e258404eb876b68ed6edc206a5f7f6c275b06'
MASK='b02da121bb4d04d19835bdc515ecb563ce0612a4f0e73bd40e51a4ba00290753'
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
IDENTITY='fa14b4d0bb8a2366457532f3a2445f5c31e3defe5c1d11165276336d22e2bebe'
PANEL=dict(zip(PANELS,('f328432fb4a40a3f03143794fe40cc687d977d94526ee37db4f97bacfe51a232','4e92b86890e8135c536a9825b56b70347109680e5c1ed06d2693f9f527f077fc')))
def release():
 z=c.item(c.pinned(HISTORY/'DELIVERY.json',RELEASE))
 c.insist(z['previous']==PRESS and z['eligibility']==MASK)
 c.pinned(OLDER/'union_input.py',z['files']['code/union_place/union_input.py']['sha256'])
 config()
 return z
def older(filename):
 pin=release()['files']['registry/union_place/'+filename]['sha256']
 return c.pinned(HISTORY/filename,pin)
def history():
 return dict(parent=RELEASE,axis=AX,metadata=INPUT,guard=GUARD,identity=IDENTITY,labels=PANEL,eligibility=MASK,
  plan=c.sha(CODE/'PLAN.md'),chronology=c.sha(Path(__file__)))
def groups(n,edges):
 # A star per key independently checks the transitive closure.
 heads=[];sinks=[]
 for row,v in edges:
  if not len(row):continue
  _,idx,back=np.unique(v,return_index=True,return_inverse=True)
  heads.append(row);sinks.append(row[idx[back.ravel()]])
 a,b=np.concatenate(heads),np.concatenate(sinks)
 graph=coo_matrix((np.ones(len(a),'i1'),(a,b)),shape=(n,n))
 return connected_components(graph,directed=False)[1].astype('i4')
def source(panel):return c.pinned(E/(panel+'.npz'),PANEL[panel])
def metadata(name,loc,origin,first):
 file=source(name)
 # No outcomes. The previously released roster fixes the authorized parent and query projection.
 j=c.read(file,'year','q_year_max','q','first','last','report_doc','report_pair','report_year','doc_id','conn','neutral','scaffold','five')
 key='conservative_'+name
 guard=c.read(c.pinned(E/'publication_guard18.npz',GUARD),key+'_query_keep',key+'_pair_keep',key+'_report_keep')
 valid=[guard[key+'_'+k+'_keep'] for k in ('query','pair','report')]
 if name==PANELS[0]:
  flags=c.read(c.pinned(E/'offaxis_identity.npz',IDENTITY),'panel_sha256','identity_query_keep','identity_pair_keep','identity_report_keep')
  c.insist(str(flags['panel_sha256'])==PANEL[name])
  for a,k in zip(valid,('query','pair','report')):a&=flags['identity_'+k+'_keep']
 query,paired,reported=valid
 c.insist(query[origin].all());c.same(j['year'][origin],first)
 lut=np.full(len(j['year']),-1,'i4');lut[origin]=loc
 row=lut[j['q']];addresses=j['report_pair']
 pair_ok=(row>=0)&paired
 labels=np.flatnonzero(pair_ok)
 mark=pair_ok[addresses]&reported
 starts=np.full(len(row),2222,'i4');ends=np.full(len(row),-1,'i4')
 np.minimum.at(starts,addresses[mark],j['report_year'][mark])
 np.maximum.at(ends,addresses[mark],j['report_year'][mark])
 c.same(starts[labels],j['first'][labels]);c.same(ends[labels],j['last'][labels])
 qlo=np.full(len(query),2222,'i4');qhi=np.full(len(query),-1,'i4')
 np.minimum.at(qlo,j['q'][labels],starts[labels]);np.maximum.at(qhi,j['q'][labels],ends[labels])
 c.same(qlo[origin],first);c.same(qhi[origin],j['q_year_max'][origin])
 raw=(row[addresses]>=0)
 # Include every registered metadata alias in the leakage audit so that an
 # extra unscored or identity-invalid report cannot silently bridge dates.
 prior=(j['year']==2024)&(j['q_year_max']==2024)
 tr=labels[prior[j['q'][labels]]]
 ok=np.isin(addresses,tr)
 c.insist(((starts[tr]==2024)&(ends[tr]==2024)).all()and (j['report_year'][ok]==2024).all())
 c.same(np.unique(row[tr]),loc[prior[origin]])
 # Keep only eligible document addresses as events. All registered chronology is still audited above.
 good=mark&ok
 lookup=np.full(len(row),-1,'i4');lookup[tr]=np.arange(len(tr))
 doc=j['doc_id'][j['report_doc']]
 c.insist(np.all(doc[good]!=''))
 c.insist((j['report_year'][raw]>=2024).all()and (j['report_year'][raw]<=2025).all())
 proof=dict(training_queries=int(prior[origin].sum()),training_pairs=int(len(tr)),reports=int(good.sum()),
    valid_total=int(len(labels)),documents=int(np.unique(doc[good]).size),dropped_cross_window=int(((first==2024)&~prior[origin]).sum()))
 kept=dict(address=tr,global_row=row[tr],paper=doc[good],report_local=lookup[addresses[good]])
 extra=dict(conn=j['conn'][origin],neutral=j['neutral'][origin],scaffold=j['scaffold'][origin],five=j['five'][origin],
     last=j['q_year_max'][origin],document=doc[raw],doc_row=row[addresses[raw]],doc_year=j['report_year'][raw])
 return kept,extra,proof
def fingerprint(f,k):
 x=np.ascontiguousarray(f[:,k])
 valid=x.any(1)
 return valid,x.view('V256').ravel()
def build():
 receipt=history()
 base=c.item(c.pinned(REAL/'input.json',INPUT))
 v=c.read(protected(REAL/'registration.npz'),'first','origin','sources','strict')
 n=len(v['first']);first=v['first'];arm=v['sources']==0;origin=v['origin']
 roster=c.read(older('portable.npz'),'arm','origin')
 c.same(arm,roster['arm']);c.same(origin,roster['origin'])
 eligible=c.read(c.pinned(REAL/'rarity/eligibility.npz',MASK),'arm','origin','transitive_all_keys','primary','component_disjoint','paper_and_key')
 c.same(arm,eligible['arm']);c.same(origin,eligible['origin']);c.same(v['strict'],eligible['primary'])
 verified={};brief={};raw={}
 for name in PANELS:
  loc=np.flatnonzero(arm==(name==PANELS[0]))
  training,aliases,proof=metadata(name,loc,origin[loc],first[loc])
  verified.update({name+'_'+k:v for k,v in training.items()})
  brief[name]=proof
  for k,x in aliases.items():
   if k.startswith('doc'):raw.setdefault(k,[]).append(x)
   else:
    if k not in raw:raw[k]=np.empty((n,*x.shape[1:]),dtype=x.dtype)
    raw[k][loc]=x;c.same(raw[k][loc],x)
  c.stamp(name,proof)
 for k in ('document','doc_row','doc_year'):raw[k]=np.concatenate(raw[k])
 old=first==2024;train=old&(raw['last']==2024);test=eligible['transitive_all_keys']
 c.insist(int(train.sum())==22294 and not (train&test).any())
 rows=np.arange(n);scaffold=raw['scaffold'];sc=scaffold!=''
 document=raw['document'];paper=raw['doc_row'];years=raw['doc_year']
 root=[(np.tile(rows,2),np.r_[raw['conn'],raw['neutral']]),(rows[sc],scaffold[sc]),(paper,document)]
 fp=raw['five'];c.insist(fp.shape==(n,5,256)and fp.dtype==np.uint8)
 for k in range(5):
  use,tags=fingerprint(fp,k)
  if k==0:c.insist(use.all())
  root.append((rows[use],tags[use]))
  c.insist(not np.intersect1d(tags[test&use],tags[old&use]).size)
  if k==0:
   cluster=groups(n,root)
   code=c.read(c.pinned(REAL/'chemistry.npz',base['files']['chemistry.npz']),'info')['info'][:,2]
   c.same(cluster,code)
 sign=groups(n,root)
 c.same(test,v['strict']&~np.isin(sign,sign[old]))
 c.insist((first[test]==2025).all()and (raw['last'][test]==2025).all()and (years[test[paper]]==2025).all())
 c.insist((years[train[paper]]==2024).all()and not np.intersect1d(document[test[paper]],document[old[paper]]).size)
 c.insist(not np.intersect1d(scaffold[test],scaffold[old]).size and sc[test].all())
 c.insist(not np.intersect1d(sign[old],sign[test]).size)
 # Group assignments among earlier queries for weighting or training folds
 # are recomputed strictly on those queries, excluding all future bridges.
 edges=[(ids[train[ids]],z[train[ids]])for ids,z in root]
 block=groups(n,edges);block[~train]=-1
 doc_block=groups(n,[edges[2]]);doc_block[~train]=-1
 for name in PANELS:
  which=arm==(name==PANELS[0])
  c.insist((test&which).sum()==(471 if name==PANELS[0]else 21470))
  brief[name].update(primary=int((test&which).sum()),train_blocks=int(np.unique(block[train&which]).size),
       train_documents_joined=int(np.unique(doc_block[train&which]).size),
       transfer_blocks=int(np.unique(sign[test&which]).size))
 out=dict(arm=arm,origin=origin,train=train,test=test,first=first,last=raw['last'],train_group=block,
    train_study=doc_block,component=sign,**verified)
 p=OUT/'chronology.npz';c.save(p,out)
 c.write(p.with_suffix('.json'),dict(inputs=receipt,rosters=brief,fields=sorted(out),data=c.sha(p),bytes=p.stat().st_size))
 c.stamp('sealed',c.sha(p.with_suffix('.json')),p.stat().st_size,brief)
if __name__=='__main__':build()

