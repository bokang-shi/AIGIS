"""Freeze competition forecasts and controls before any outcome is joined."""
from union_input import *
import union_core as live
IP='59ac3d64ce318cc6bf6ae3f95e389c3103627a12a3ddae23c4d71be2d7d9144f'
FIELDS=('refine','strict','specific','supplement','priority','response','confidence','specific_confidence','safe','matches','queue',*live.HISTORY)
def contract():
 proof=c.item(c.pinned(OUT/'inputs.json',IP))
 c.insist(proof['inputs']==config())
 return proof
def load():
 proof=contract()
 x=c.read(c.pinned(OUT/'inputs.npz',proof['data']),*proof['fields'])
 a=index()
 for k in ('origin','arm'):c.same(a[k],x[k])
 return {**a,**x}
def here():
 return dict(source=IP,method=c.sha(CODE_UNION/'union_core.py'),plan=c.sha(CODE_UNION/'PLAN.md'),driver=c.sha(Path(__file__)))
def packet(x,ix):return {k:x[k][ix]for k in FIELDS}
def table(x):return np.column_stack([x[k]for k in (*live.BASES,'queue')])
def results(x,ix):
 p=packet(x,ix);a,b=x['known'],x['compatible']
 w=live.design(a,b,p)
 o=dict(live.run(w))
 # Reverse assigned temporal identities among valid projected positions, preserving opportunity,
 # coverage, rank scores and missing slots. Remap to original candidate addresses for storage.
 rev=p['supplement'].copy();h=rev>=0
 _,j=np.where(h)
 f=np.cumsum(h,1)
 rr=np.maximum(0,h.sum(1)[:,None]-f)
 ix0=np.cumsum(h.sum(1))-h.sum(1)
 rev[h]=rev[h][(rr+ix0[:,None])[h]]
 shifted=live.design(a,b,{**p,'supplement':rev})
 addresses=live.match(shifted['ids'],w['ids'])-1
 addresses=np.column_stack((addresses,np.broadcast_to(np.arange(30,40),w['queue'].shape)))
 for name in ('uncertain','pressure'):
  selection=live.collect(*live.ranked(shifted,'combined'),shifted['source'][name])
  slots=live.take(addresses,selection);c.insist(slots.min()>=0)
  o['reverse__'+name]=slots.astype('u1')
 diagnostics=dict(vote=np.column_stack(list(w['source'].values())),union=w['allowed'].sum(1),outside=(w['allowed']&~w['covered']).sum(1),
   lead_coverage=w['covered'][:,0],n_service=(p['supplement']>=0).sum(1),spread=w['spread'],agreement=w['agreement'],
   lead_strict=w['r']['strict'][:,0],lead_history=w['r']['supplement'][:,0],lead_specific=w['r']['specific'][:,0])
 return o,diagnostics
def main():
 x=load();N=len(x['arm'])
 forecasts={};diag={}
 for i in range(0,N,640):
  ix=slice(i,i+640);predictions,s=results(x,ix)
  for group,rows in ((predictions,forecasts),(s,diag)):
   for name,v in group.items():
    if name not in rows:rows[name]=np.empty((N,*v.shape[1:]),v.dtype)
    rows[name][ix]=v
  if i%12800==0:c.stamp('predicted',i,list(predictions)[:2])
 proof=here();bank=table(x)
 coverage={}
 for name,idx in forecasts.items():
  c.insist(idx.min()>=0 and idx.max()<40)
  actual=live.take(bank,idx);c.valid(actual)
  advertised=idx<30;c.same(advertised,x['known'][actual])
  if name.startswith('direct__'):c.insist(advertised.all())
  # Unfamiliar admission must always be an ordered prefix of the same queue.
  c.same(idx[~advertised].astype('i4'),(np.cumsum(~advertised,1)+29)[~advertised])
  coverage[name]=dict(familiar=int(advertised.sum()),all_familiar=int(advertised.all(1).sum()),
         first=int(advertised[:,0].sum()),ids=c.digest(actual.astype('i2')))
 for k in ('strict','refine'):c.same(x[k],live.take(bank,forecasts['direct__'+k]))
 c.same(x['queue'],live.take(bank,forecasts['unfamiliar']))
 # Duplicate parents and unrelated singleton groupings over both rosters.
 pick=np.array([0,1,277,0,1851,2651,31148,N-1,1])
 tests=0
 for ix in [pick]+[pick[j:j+1]for j in range(len(pick))]:
  out,stats=results(x,ix)
  for name,v in out.items():c.same(v,forecasts[name][ix]);tests+=v.size
  for name,v in stats.items():c.same(v,diag[name][ix])
  c.same(live.predict(x['known'],x['compatible'],packet(x,ix)),live.take(bank[ix],out['pressure_0']))
 neg=0
 for move in ('duplicate','unsafe','known','invalid','historical','signed','address'):
  attempt=packet(x,pick)
  if move=='duplicate':attempt['refine'][:,0]=attempt['refine'][:,1]
  if move=='unsafe':attempt['safe'][:]=False
  if move=='known':attempt['queue'][:,0]=attempt['refine'][:,0]
  if move=='invalid':attempt['supplement'][:,0]=-2
  if move=='historical':attempt['matches'][:,0]=True
  if move=='signed':attempt['response'][0,0]=np.nan
  if move=='address':attempt['standard']=attempt['standard'][:,:10]
  try:live.predict(x['known'],x['compatible'],attempt)
  except ValueError:neg+=1
 c.insist(neg==7)
 keys={k:x[k]for k in ('arm','origin')}
 p=OUT/'frozen.npz';q=OUT/'diagnostics.npz'
 c.save(p,{**keys,**forecasts});c.save(q,{**keys,**diag})
 info=dict(inputs=proof,n=N,diagnostics=c.sha(q),roles=list(live.ROLE),coverage=coverage,data=c.sha(p),isolation=tests,
    negative=neg,bytes=p.stat().st_size+q.stat().st_size)
 c.write(OUT/'frozen.json',info)
 c.stamp('sealed',c.sha(OUT/'frozen.json'),len(coverage),info['bytes'])
if __name__=='__main__':main()

