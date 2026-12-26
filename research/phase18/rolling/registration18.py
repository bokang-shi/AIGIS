"""Reconstruct de-duplicated dated observation panels and admission partitions."""
from competition18 import *
sys.path[:0]=[str(HERE.parent/d)for d in ('chemistry','evaluation','renewal')]
import timeline_features18 as tl
from joint_broad_identity18 import groups,canonical
from roster18 import split
DOC='rolling_registration_'
def frame(day,e):
 cutoff=int(day[:4])
 early=bank.foundation(day+'/episodes','queries','first','papers')
 fp,key,_,yr,native=bank.snapshots(day)
 assert cutoff==yr and np.array_equal(early['queries'],native['origin'])
 n=len(fp);q=np.arange(n);orig=early['queries']
 assert np.all(np.diff(orig)>0)
 # Source-year availability is fixed for every document, including trials with several dates.
 reg=(e['year']>cutoff)&(e['year']<=cutoff+2)&np.isin(e['lig'],orig)
 row=np.searchsorted(orig,e['lig'][reg]);doc=e['doc'][reg];date=e['year'][reg]
 assert np.array_equal(np.unique(np.c_[row,doc],axis=0),early['papers'])
 first=np.full(n,3000,'i4');last=np.zeros(n,'i4')
 np.minimum.at(first,row,date);np.maximum.at(last,row,date)
 assert np.array_equal(first,early['first'])
 sc=key['scaffold'].astype('U');keep=sc!='';assert keep.all()
 edges=[(row,doc),(q,sc),(np.tile(q,2),np.r_[key['conn'],key['neutral']])]
 for k in range(5):
  x=np.ascontiguousarray(fp[:,k]);ok=x.any(1)
  edges.append((q[ok],x.view('V256').ravel()[ok]))
  if k==0:assert ok.all()
 g=groups(n,edges)
 old=first==cutoff+1;tr=old&(last==cutoff+1)
 te=(~old)&~np.isin(g,g[old])
 assert (first[te]==cutoff+2).all()and (last[te]==cutoff+2).all()
 assert not np.intersect1d(g[te],g[old]).size and not te[row[date==cutoff+1]].any()
 for i,j in edges:assert not np.intersect1d(j[te[i]],j[old[i]]).size
 restricted=[(i[tr[i]],v[tr[i]])for i,v in edges]
 block=groups(n,restricted);dgroup=groups(n,restricted[:1])
 # Only responses whose whole molecule history inside the window is strictly first-year.
 ix=np.flatnonzero(tr);jx=np.flatnonzero(te)
 ix0=np.flatnonzero(reg)[tr[row]]
 assert np.all(e['year'][ix0]==cutoff+1)
 sel,alias,_=canonical(fp[ix],key['conn'][ix],key['neutral'][ix])
 assert np.array_equal(block[ix[sel]][alias],block[ix])
 fold=split(block[ix],7)
 def collapse(mapping):
  i=np.searchsorted(ix,trrow)
  k=mapping[i].astype('i8')*TARGETS+e['t'][ix0]
  u,inv,count=np.unique(k,return_inverse=True,return_counts=True)
  a=np.bincount(inv.ravel(),weights=e['active'][ix0])
  y=np.where(a==count,1,np.where(a==0,-1,0)).astype('i1')
  return (u//TARGETS).astype('i4'),(u%TARGETS).astype('i4'),y
 trrow=row[tr[row]]
 train_q,train_t,train_y=collapse(np.arange(len(ix)))
 j,t,y=collapse(alias)
 # Query and target must agree even after mapping aliases to the representative structure.
 assert np.array_equal(fold[sel][alias],fold)
 assert np.array_equal(orig[trrow],e['lig'][ix0])
 info=dict(day=day,training=len(ix),aliases=len(ix)-len(sel),queries=n,second=int((~old).sum()),
  crossing=int((old&~tr).sum()),blocked=int((~old&~te).sum()),eligible=len(jx),
  training_groups=np.unique(block[ix]).size,groups=np.unique(g[te]).size,measurement_targets=np.unique(t).size,
  active=int((y>0).sum()),weak=int((y<0).sum()),ambiguous=int((y==0).sum()),response_pairs=len(train_t),
  papers=np.unique(doc[te[row]]).size,imputed=int(e['imputed'][np.flatnonzero(reg)[te[row]]].sum()))
 arrays=dict(train=ix,test=jx,representatives=ix[sel],reference=j,targets=t,labels=y,
   train_row=train_q,train_target=train_t,train_y=train_y,group=g[te],train_group=block[ix],study=dgroup[ix[sel]][j],
   assignment=fold[sel],block=block[ix[sel]],fold=fold,origin=orig)
 return arrays,info
if __name__=='__main__':
 _,e=tl.history()
 for day in WINDOWS[1:]:
  name=DOC+day
  if (J/(name+'.json')).exists():
   assert verified(name)['code']==sha(Path(__file__));continue
  dat,info=frame(day,e);stamp(info)
  path=P/day/'registration.npz';compressed(path,**dat)
  done(name,[path],plan=PLAN,code=sha(Path(__file__)),experiment=info,bank=tl.BANK,guard=tl.GUARD,
       dating=tl.DATING,study=tl.ASSAY,fingerprints=bank.FIVE,keys=bank.PINS['evaluation/donor_keys.npz'],
       source=bank.PINS[bank.HOME+day+'/episodes.npz'],dependency=sha(Path(tl.__file__)))
