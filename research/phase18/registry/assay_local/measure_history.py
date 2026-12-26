"""Out-of-time assay scoring for a pure historical scale estimate."""
from assay_kernel import *
def tables(m):
 def fixed(z):
  n=np.diff(z.indptr);check(n.max()<=12)
  rows=np.repeat(np.arange(N),n);j=np.arange(z.nnz)-z.indptr[rows]
  d=np.zeros((N,12),'i4');v=np.zeros((N,12),'f')
  d[rows,j]=z.indices;v[rows,j]=z.data
  return d,v
 return NS(base=fixed(m.matrix),permuted=fixed(m.control))
def ownership(model):
 inv=np.full(N,-1,'i4');inv[model.a.receptor]=np.arange(len(model.a.receptor))
 return inv
def projection(z,terms,rev,q,t):
 # This single function also scores an unlabelled candidate slate.
 d=rev[t];direct=d>=0
 target=(*terms.base,);shaken=(*terms.permuted,)
 def transfer(v,graph):
  j,w=graph
  return np.sum(w[t]*v[q[:,None],j[t]],axis=1,dtype='f8').astype('f')
 rec={}
 for key,v in z.items():
  check(v.shape[1]==int(rev.max()+1))
  rec['direct_'+key]=v[q,d.clip(min=0)]*direct
  rec['neighbour_'+key]=transfer(v,target)
  rec['average_'+key]=np.mean(v,axis=1,dtype='f8').astype('f')[q]
  if key=='response':
   rec['neighbour_mismatch']=transfer(v,shaken)
   rec['direct_mismatch']=rec['neighbour_response']
 rec['direct_ok']=direct
 rec['neighbour_ok']=target[1][t].sum(1)>0
 return rec
def prepare(c,model):
 p=WORK/(c.date+'_links.npz')
 if p.exists()and p.with_suffix('.json').exists():
  h=item(p.with_suffix('.json'))
  check(h['code']==sha(Path(__file__))and h['weights']==sha(WORK/(c.date+'_weights.json')))
  a=load(pin(p,h['table']),'true_d','true_w','null_d','null_w')
  return NS(base=(a['true_d'],a['true_w']),permuted=(a['null_d'],a['null_w']))
 bank=links(c,model.a.receptor);m=tables(bank)
 for ids,w in (m.base,m.permuted):
  check(ids.min()>=0 and ids.max()<len(model.a.receptor))
  check(np.max(w.sum(1))<=1.00001 and (w>=0).all())
  sg=get_axis().seq_group
  check(not np.any((sg[:,None]==sg[model.a.receptor[ids]])&(w>0)))
 room(6*2**20)
 save(p,true_d=m.base[0],true_w=m.base[1],null_d=m.permuted[0],null_w=m.permuted[1])
 note(p.with_suffix('.json'),dict(table=sha(p),date=c.date,weights=sha(WORK/(c.date+'_weights.json')),link=bank.info,
          code=sha(Path(__file__)),axis=AX))
 return m
def calibration(c,model,m):
 a=cells(c,True)
 check(not np.intersect1d(model.a.doc,a.doc).size and not np.intersect1d(model.a.ids,a.ids).size)
 q=encode_ids(a.ids,model.par)
 rev=ownership(model);target=a.receptor[a.t]
 out={};valid=np.zeros(len(a.q),bool);start=time.time()
 for i in range(0,len(q),128):
  batch=q[i:i+128];raw=evaluate_cpu(model,batch)
  if i==0:
   check(all(np.array_equal(raw[k][[0,40,3]],v)for k,v in evaluate_cpu(model,batch[[0,40,3]]).items()))
  loc=np.flatnonzero((a.q>=i)&(a.q<i+len(batch)))
  r=projection(raw,m,rev,a.q[loc]-i,target[loc])
  if not out:out={k:np.empty(len(a.q),dtype=v.dtype)for k,v in r.items()}
  for k,v in r.items():out[k][loc]=v
  check(not valid[loc].any());valid[loc]=True
  if not i%4096:log('dated calibration',i,len(q),'seconds',round(time.time()-start,1),'MiB',status())
 check(valid.all()and all(np.isfinite(v).all()for v in out.values()))
 p=WORK/'calibration.npz'
 room(3*2**20)
 save(p,**out,axis=AX,exposure=a.index)
 note(p.with_suffix('.json'),dict(code=sha(Path(__file__)),source=a.info,candidate=sha(p),
   weights=sha(WORK/(c.date+'_weights.json')),links=sha(WORK/(c.date+'_links.json'))))
 log('calibration',len(valid),int(out['direct_ok'].sum()),int(out['neighbour_ok'].sum()),sha(p))
def main():
 for date in sys.argv[1:]or FITS:
  check(date in FITS)
  c=cut(date);model=training(c);m=prepare(c,model)
  if date==CAL:calibration(c,model,m)
  del model,m,c;gc.collect()
if __name__=='__main__':main()

