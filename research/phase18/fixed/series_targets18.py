"""Pair aggregation for historical rolling-origin cohorts and development diagnostics.

No trainer may call development scoring with the original or supported_late
outcomes. A signed historical observation is not implied by an unreported pair.
"""
from series_locations18 import *
def history(wide,slot,query):
 assert slot in (1,2,3,4)
 z=roster_full(slot)if wide else episode(slot)
 assert np.array_equal(query,z['query'])
 ix=z['eval']
 if wide:
  assert sha(DIRECTION)==OLD_PINS[DIRECTION.name]and sha(WIDE)==FULL_PINS[WIDE.name]
  with np.load(DIRECTION,allow_pickle=False)as f:
   lig=np.searchsorted(z['broad_index'],f['assay_lig'][ix])
   t=f['assay_t'][ix];y=f['assay_y'][ix];doc=f['assay_doc'][ix];year=f['assay_year'][ix]
   eligible=f['eligible'];src=f['assay_source'][ix]
  origin=read(WIDE,'identity_group','scaffold_group')
  identity=origin['identity_group'][query]
  scaffold=origin['scaffold_group'][query]
 else:
  assert sha(SOURCE)==PINS[SOURCE.name]
  with np.load(SOURCE,allow_pickle=False)as f:
   lig=f['lig'][ix];t=f['t'][ix];y=f['y'][ix];doc=f['doc'][ix];year=f['year'][ix]
   eligible=f['eligible'];src=f['src'][ix]
   identity=f['identity_group'][query]
   scaffold=np.unique(f['scaffold'][query],return_inverse=True)[1].ravel()
 q=np.searchsorted(query,lig)
 assert np.array_equal(query[q],lig)
 assert np.all(year>=z['meta']['start'])and np.all(year<=z['meta']['last'])
 assert np.all(np.isin(y,[0,1]))
 # A conflict still indicates the pair was observed. It never supplies a
 # conditional active/weak sign or a binary relevance observation.
 pairs,back=np.unique(q.astype('i8')*TGT+t,return_inverse=True)
 back=back.ravel();n=np.bincount(back)
 count=np.bincount(back,weights=y)
 labels=np.where(count==0,-1,np.where(count==n,1,2)).astype('i1')
 qq,tt=np.divmod(pairs,TGT);use=eligible[tt]
 positive=(labels==1);negative=(labels==-1)
 summary=dict(queries=len(query),events=len(ix),year_min=int(year.min()),year_max=int(year.max()),
    documents=np.unique(doc).size,eligible_pairs=use.sum(),pairs=len(pairs),eligible_active=(positive&use).sum(),
    eligible_weak=(negative&use).sum(),eligible_conflicts=((labels==2)&use).sum(),
    active_outside=(positive&~use).sum(),weak_outside=(negative&~use).sum(),
    queries_with_eligible=np.unique(qq[use]).size,queries_positive=np.unique(qq[use&positive]).size,
    identity_groups=np.unique(identity).size,digest=digest(pairs),labels=digest(labels))
 return dict(q=qq[use],t=tt[use],sign=labels[use],eligible=eligible,identity=identity,
   scaffold=scaffold,summary=summary,n=len(query),report_q=q,report_doc=doc,report_src=src)
def signs(lookup,ids):
 assert len(ids)==lookup['n']
 out=np.zeros_like(ids,dtype='i1')
 keys=lookup['q'].astype('i8')*TGT+lookup['t'];values=lookup['sign']
 order=np.argsort(keys);keys=keys[order];values=values[order]
 assert len(keys)>0 and np.all(np.diff(keys)>0)
 for start in range(0,len(ids),4096):
  j=np.arange(start,min(start+4096,len(ids)))
  actual=j[:,None].astype('i8')*TGT+ids[j]
  loc=np.searchsorted(keys,actual).clip(max=len(keys)-1)
  ok=(keys[loc]==actual)&(ids[j]>=0)
  out[j]=np.where(ok,values[loc],0)
 return out
def episode_sets(wide):
 identities=[];documents=[];results=[]
 for slot in (1,2,3,4):
  reg=roster_full(slot)if wide else episode(slot)
  data=history(wide,slot,reg['query'])
  if identities:
   assert not np.intersect1d(np.concatenate(identities),data['identity']).size
   assert not np.intersect1d(np.concatenate(documents),data['report_doc']).size
  identities.append(data['identity'])
  documents.append(data['report_doc'])
  results.append(data['summary'])
 return results
if __name__=='__main__':
 for wide in (False,True):print(role(wide),episode_sets(wide))
