from freeze_union import *
import leader_core as front
STEPS=('base','prior','protected')
SOURCE='0d29766d3e26c1417aa2cdde95f8bf5f4380b25132284e23a17cb706d5a7f46f'
def add(x):
 bank=c.read(protected(SOURCES/'spatial/historical.npz'),'site_counts','cover_standard_counts')
 prior=front.prior(*(bank[k].sum(0)for k in ('site_counts','cover_standard_counts')))
 for name in STEPS:x[name]=np.empty_like(x['refine'])
 for tag in PANELS:
  m=x['arm']==(tag=='offaxis')
  p=c.read(c.pinned(SOURCES/'cross_assay'/('integrated_'+tag+'.npz')),'origin','strict_all_base','strict_all_prior','strict_all_prior_sure')
  s=c.subset(p,x['origin'][m])
  for name,key in zip(STEPS,('strict_all_base','strict_all_prior','strict_all_prior_sure')):
   x[name][m]=s[key];c.same(x[name][m],s[key])
 k=x['known'];h=(.68*x['confidence']+.32*x['specific_confidence'])
 lead=(~k[x['base'][:,0]])&(x['base'][:,0]==x['prior'][:,0])
 c.same(lead|(h<.48),~k[x[ORDER[1]][:,0]]);c.same(k[x['protected']],k[x[ORDER[0]]])
 c.insist(lead.sum()==1022+6159)
 return prior
def pin():
 receipt=c.item(c.pinned(OUT/'metrics.json',SOURCE))
 c.insist(c.item(c.pinned(OUT/'frozen.json',receipt['seal']))['inputs']==here())
 return dict(source=SOURCE,driver=c.sha(Path(__file__)),method=c.sha(CODE_UNION/'leader_core.py'),plan=c.sha(CODE_UNION/'PLACE.md'))
def rows(x,ix):
 return {**packet(x,ix),**{k:x[k][ix]for k in STEPS}}
def methods(x,b,j):return front.run(*front.challenge(x['known'],x['compatible'],rows(x,j),b))
def main():
 inputs=pin()
 x=load();prior=add(x)
 n=len(x['arm']);s=table(x)
 out={}
 for i in range(0,n,640):
  sel=slice(i,i+640)
  for name,addresses in methods(x,prior,sel):
   if name not in out:out[name]=np.empty((n,10),'u1')
   out[name][sel]=addresses
  if i%12800==0:c.stamp('forecast',i)
 proof={}
 for k,idx in out.items():
  order=live.take(s,idx);c.valid(order);m=idx>=30
  c.same(m,~x['known'][order]);c.same(idx[m],(m.cumsum(1)+29)[m])
  proof[k]=c.digest(order.astype('i2'))
 test=0
 for j in [np.array([99,98,60,99,n-1,15029]),np.array([2443]),np.array([8522])]:
  for name,a in methods(x,prior,j):c.same(a,out[name][j]);test+=a.size
  c.same(front.forecast(x['known'],x['compatible'],rows(x,j),prior),live.take(s[j],out['confirmed_0.0'][j]))
 p=OUT/'leaders.npz'
 c.save(p,{**out,**{k:x[k]for k in (*STEPS,'arm','origin')},'rarity':prior})
 c.write(p.with_suffix('.json'),dict(inputs=inputs,proof=proof,data=c.sha(p),pass_positions=test,bytes=p.stat().st_size))
 c.stamp('frozen',c.sha(p.with_suffix('.json')),len(proof),p.stat().st_size)
if __name__=='__main__':main()

