"""Training-only transfer of registered sites through human receptor alignments."""
from masks import BANKS
from source import *
ARMS=('overlap','alignment','contact','compact','near','matched','matched_compact','matched_near','sequence','no_geometry',
      'matched_alignment','mapped_only','sequence_path')
ROUTES=('domain','disconnected')
def bank():
 p=OUT/'masks.npz';check(p);z=read(p)
 assert tuple(z['names'])==BANKS and sha(BANK)==PINS[BANK]
 return NS(**z)
def permute(z,f):
 events=np.flatnonzero(z.train[f]);labels=z.recipient[events]
 rng=np.random.default_rng(570828+f)
 perm=np.arange(len(z.recipient),dtype='i4')
 for key in np.unique(labels):
  ids=rng.permutation(events[labels==key]);perm[ids]=np.roll(ids,1)
 assert np.array_equal(np.sort(perm[events]),events)and np.array_equal(z.recipient[perm],z.recipient)
 return perm
def loadsrc(route):
 assert route in ROUTES
 rows=OUT/('segments.npz'if route=='domain'else'disconnected.npz')
 align=OUT/f'align_{route}.npz';p=OUT/'anchors.npz';s=OUT/'segments.npz'
 files0=[s,p,rows,align,*[OUT/f'{route}_{k}.npz'for k in ('hybrid','sequence')]]
 for path in set(files0):check(path)
 a=read(s,'site','domain_stop');g=read(p,'count','valid')
 h=read(rows,'edges')if route=='domain'else read(rows,'edges','order','names','banks')
 if route=='domain':edges=h['edges'][:int(a['domain_stop'])];order=None
 else:
  edges=h['edges'];order=h['order'];assert tuple(h['names'])==BANKS and str(h['banks'])==sha(OUT/'masks.npz')
 b=read(align,'hybrid_score','sequence_score','segments');assert str(b['segments'])==sha(rows)
 r=read(files0[-2],'offset','slot','edges','raw');t=read(files0[-1],'offset','slot','edges','raw')
 assert str(r['edges'])==str(t['edges'])==sha(rows)
 assert np.array_equal(r['slot'],t['slot'])and np.array_equal(r['offset'],t['offset'])and g['valid'][r['slot']].all()
 e=np.repeat(np.arange(len(edges),dtype='i4'),np.diff(r['offset']))
 j=a['site'][r['slot']];assert len(e)==len(j)
 return NS(route=route,edges=edges,order=order,e=e,j=j,count=g['count'],slot=r['slot'],raw=r['raw'],sequence=t['raw'],
    hybrid_score=b['hybrid_score'],sequence_score=b['sequence_score'],src=[*files0,*[v.with_suffix('.json')for v in files0]])
def global_score(score,length,scale):
 # Deliberately a length correction, not a parametric significance level.
 return np.clip((score.astype('f')/scale-3.*np.log(length))/(5.*np.sqrt(length)),.01,1.)
def contacts(raw,n):
 m=raw[...,0];agree=raw[...,4];pairs=raw[...,3]
 valid=(m>=4)&(pairs>=4)
 coverage=m.astype('f')/n[:,None]
 sequence=raw[...,2].astype('f')/10000.
 geometry=agree.astype('f')/np.maximum(4*pairs,1)
 assert ((geometry<=1.)&(sequence<=1.)&(coverage<=1.)).all()
 mapped=valid*coverage**1.5
 local=mapped*(.15+.85*sequence)
 w=local*(.2+.8*geometry)**2
 return valid,w,local,mapped
def select(data,z,f):
 tr=z.train[f];mask=tr[data.j]
 if data.order is not None:mask&=data.order[data.e,f]>0
 return np.flatnonzero(mask).astype('i4')
def evaluate(data,z,f,idx):
 e=data.e[idx];j=data.j[idx];n=data.count[data.slot[idx]]
 d,t,b,c,k,l,_=data.edges[e].T
 assert np.array_equal(d,z.recipient[j])and n.min()>=4 and z.train[f,j].all()
 length=(c-b).astype('f')*(l-k)
 natural=np.ones(len(e),'f')if data.order is None else 5./(4.+data.order[e,f].astype('f'))
 quality=global_score(data.hybrid_score[e],length,2.5)
 primary=np.sqrt(quality)*natural
 seq=global_score(data.sequence_score[e],length,1.)
 valid,obs,local,mapped=contacts(data.raw[idx],n)
 _,amino,_,_=contacts(data.sequence[idx,:1],n)
 common=valid.all(1)
 w=np.empty((len(j),len(ARMS)),'f')
 w[:,0]=natural;w[:,1]=primary
 w[:,2:5]=obs*primary[:,None];w[:,5:8]=w[:,2:5]*common[:,None]
 w[:,8]=amino[:,0]*natural*np.sqrt(seq);w[:,9]=local[:,0]*primary
 w[:,10]=primary*common;w[:,11]=mapped[:,0]*primary;w[:,12]=natural*np.sqrt(seq)
 assert (w>=0.).all()and (w<=1.00001).all()and np.isfinite(w).all()
 return t,j,w
def compress(target,index,values,n):
 code=target.astype('i8')*n+index
 order=np.argsort(code,kind='stable');k=code[order]
 first=np.r_[0,np.flatnonzero(np.diff(k))+1]
 return target[order[first]],index[order[first]],np.maximum.reduceat(values[order],first,axis=0)
def make(data,z,f):
 idx=select(data,z,f)
 if not len(idx):return np.empty(0,'i4'),np.empty(0,'i4'),np.empty((0,len(ARMS)),'f')
 # Pool repeated intervals with max. No positive bonus for domain multiplicity.
 if len(idx)>350000:
  result=[evaluate(data,z,f,idx[s:s+160000])for s in range(0,len(idx),160000)]
  t,j,w=[np.concatenate(v,axis=0)for v in zip(*result)];del result
 else:t,j,w=evaluate(data,z,f,idx)
 if data.route=='domain':t,j,w=compress(t,j,w,len(z.entity))
 else:assert np.all(np.diff(t)>=0) # one full-sequence edge per ordered pair
 return t,j,w
def spanning():
 # A non-localized timing-matched control. An old and present Pfam family
 # must coincide for donor and receiver, but contact occupancy is ignored.
 x=axis();spans,_=domains(x)
 t=[];k=[]
 for i,available in enumerate(spans):
  for fam in sorted({v[0]for v in available}):t.append(i);k.append(fam)
 rel=sparse.csr_matrix((np.ones(len(t),'i2'),(t,k)),shape=(N,max(k)+1))
 keep=read(OUT/'segments.npz','mask')['mask'];assert keep.dtype==bool
 return x.seq_group,rel.multiply(keep[:,None]).tocsr()
def broad(f,z,domain):
 seq,m=domain
 ix=np.flatnonzero(z.train[f]);r=z.recipient[ix]
 t,j=(m@m[r].T).nonzero();ok=seq[t]!=seq[r[j]]
 t=t[ok].astype('i4');j=ix[j[ok]].astype('i4')
 order=np.argsort(t,kind='stable')
 return t[order],j[order],np.ones((len(j),1),'f')
def stats(t,j,w,keys,z,f,route):
 known=np.isin(I,z.recipient);test=z.recipient[z.test[f]]
 perm=permute(z,f);x=axis()
 records=[]
 assert not np.any(x.seq_group[t]==x.seq_group[z.recipient[j]])
 assert z.train[f,j].all()
 for i,k in enumerate(keys):
  ok=w[:,i]>0;v=t[ok];n=np.bincount(v,minlength=N)
  records.append(dict(fit=BANKS[f],route=route,arm=k,edges=int(ok.sum()),events=len(np.unique(j[ok])),
    mobile=int((perm[j[ok]]!=j[ok]).sum()),targets=int((n>0).sum()),new=int(((n>0)&~known).sum()),
    opportunity=int((n[test]>0).sum()),held=len(test),donors=len(np.unique(z.recipient[j[ok]])),worst=int(n.max())))
 return records
if __name__=='__main__':
 tic=time.time();z=bank();allstats=[];source=[OUT/'masks.npz',HERE/'source.py',HERE/'transport.py',*PINS]
 for route in ('domain','disconnected','broad'):
  if route=='broad':data=spanning();keys=('any_pfam',)
  else:data=loadsrc(route);source.extend(data.src);keys=ARMS
  for f,k in enumerate(BANKS):
   a=make(data,z,f)if route!='broad'else broad(f,z,data)
   cur=stats(*a,keys,z,f,route);allstats.extend(cur)
   v=cur[2]if len(cur)>1 else cur[0]
   print(route,k,cur[0]['edges'],v['edges'],v['targets'],v['new'],v['opportunity'],round(time.time()-tic,2),flush=True)
   del a
  del data;gc.collect()
 p=OUT/'transport.tsv';table(p,allstats)
 dump(p.with_suffix('.json'),dict(axis=AX,digest=sha(p),sources=files(source),arms=ARMS,
  design='Full reviewed axis. Pooled by best interval per historical contact event. Each disconnected route reselects donors per split.'))

