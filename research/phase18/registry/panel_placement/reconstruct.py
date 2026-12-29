"""Independent reciprocal-score arithmetic and membership/order controls."""
from contract import *
def validate():
 f=SAVE/'api.json';r=item(f)
 insist(r['source']==SHA and not r['cuda'])
 for k,p in [('contract','contract.py'),('design','DESIGN.md'),('placement','portfolio.py'),('replay','apply.py')]:
  pinned(HERE/p,r[k])
 for k in CASES:pinned(SAVE/(k+'_service.npz'),r['archive'][k]['data'])
 return sha(f)
def exchange_slots(full,ranked,open_slots):
 k=open_slots.cumsum(1)-1
 y=np.where(open_slots,np.take_along_axis(ranked,k.clip(min=0),axis=1),full)
 insist(y.min()>=0);return y.astype(full.dtype)
def apply_scores(full,open_slots,body,supp,mode='combined'):
 # Body and supplement are already masked. Rank denominators count eligible IDs only.
 values=[];ids=np.column_stack((supp,body))
 ok=ids>=0
 duplicate=np.zeros_like(ok)
 duplicate[:,10:]=(body[:,:,None]==supp[:,None,:]).any(2)
 for x,weight in [(body,.55),(supp,.45)]:
  use=x>=0
  term=np.where(use,weight*1.7/(.7+use.cumsum(1)),0.)
  values.append(((ids[:,:,None]==x[:,None,:])*term[:,None,:]).sum(2))
 score=(values[0].astype('f')+values[1]).astype('f')
 if mode=='direct':
  score=np.broadcast_to(np.arange(20.,0.,-1.),ids.shape)
 if mode=='order':
  inside=(ids[:,:,None]==full[:,None,:]).any(2)
  ok&=inside
 if mode=='head':
  lead=np.where(open_slots,full,-1)[np.arange(len(full)),open_slots.argmax(1)]
  score[ids==lead[:,None]]=9.
 order=np.argsort(-np.where(ok&~duplicate,score,-1.),axis=1,kind='stable')[:,:10]
 take=np.take_along_axis(ids,order,axis=1)
 return exchange_slots(full,take,open_slots)
def membership(full,merged):
 sameids=full[:,:,None]==merged[:,None,:]
 keep=sameids.any(2);incoming=~sameids.any(1)
 out=full.copy()
 same((~keep).sum(1),incoming.sum(1))
 out[~keep]=merged[incoming]
 same(out[keep],full[keep]);same(np.sort(out),np.sort(merged))
 return out
def pad(full,known,strict):
 used=known[full]
 side=np.where(used,full,-1)
 duplicate=(strict[:,:,None]==side[:,None,:]).any(2)
 tail=np.where(~duplicate,strict,-1)
 pile=np.column_stack((side,tail))
 avail=pile>=0
 body=pile[avail&(avail.cumsum(1)<=10)].reshape(-1,10)
 valid(body,known)
 return body
def permuted(full,m,side):
 key=m.known[full].sum(1)*121+m.compatible[full].sum(1)*11+(side>=0).sum(1)
 random=np.random.default_rng(61723)
 index=np.arange(len(key));out=index.copy()
 for g in np.unique(key):
  z=random.permutation(np.flatnonzero(key==g))
  out[z]=np.roll(z,1)
 same(np.sort(out),index);same(key,key[out])
 return out
def reconstruct(d,m,key,y):
 original=d.orders[key]
 swap=m.compatible[original]
 incoming=d.forecast['supplement']
 mismatch=permuted(original,m,incoming)
 strict=d.facts['strict_restricted']
 out={tag:np.empty_like(original)for tag in ('projected','admission','direct','head','reversed','placebo','strict_padding')}
 for i in range(0,len(y),1024):
  k=slice(i,i+1024)
  full=original[k];avail=swap[k];body=d.direct[k]
  same(pad(full,m.known,body),body)
  c=np.where(m.compatible[body],body,-1);v=incoming[k]
  actual=apply_scores(full,avail,c,v)
  same(actual,y[k])
  out['projected'][k]=apply_scores(full,avail,c,v,'order')
  out['admission'][k]=membership(full,actual)
  out['direct'][k]=apply_scores(full,avail,c,v,'direct')
  out['head'][k]=apply_scores(full,avail,c,v,'head')
  out['reversed'][k]=apply_scores(full,avail,c,v[:,::-1])
  out['placebo'][k]=apply_scores(full,avail,c,incoming[mismatch[k]])
  alt=pad(full,m.known,strict[k])
  alt=np.where(m.compatible[alt],alt,-1)
  out['strict_padding'][k]=apply_scores(full,avail,alt,v)
 same(np.sort(out['projected']),np.sort(original))
 first=swap&(swap.cumsum(1)==1)
 same(out['head'][first],original[first])
 for x in out.values():
  valid(x);same(x[~swap],original[~swap]);same(m.compatible[x],swap)
 return out,mismatch
def main():
 lock=validate();m=tables();summary={}
 for name in CASES:
  d=ingredients(name,m)
  f=read(SAVE/(name+'_service.npz'),'origin','index',*ORDERS)
  same(d.origin,f['origin']);same(d.rows,f['index'])
  extra=dict(origin=d.origin,index=d.rows)
  profile={}
  for k in ORDERS:
   controls,ix=reconstruct(d,m,k,f[k])
   valid(f[k]);fixed=(ix==np.arange(len(ix)))
   profile[k]=dict(permuted=int((~fixed).sum()),singleton=int(fixed.sum()),service_positions=f[k].size,
         movements={tag:int((x!=d.orders[k]).any(1).sum())for tag,x in controls.items()})
   extra[k+'__swaps']=ix.astype('i4')
   for tag,x in controls.items():extra[k+'__'+tag]=x
   stamp(name,k,profile[k])
  p=SAVE/(name+'_controls.npz')
  save(p,extra);summary[name]=dict(digest=sha(p),checks=profile)
 output=SAVE/'frozen.json'
 write(output,dict(api=lock,sets=summary,code=sha(Path(__file__))))
 stamp('locked',sha(output))
if __name__=='__main__':main()

