from partner_stack18 import *
from partner_utility18 import advocate
from partner_pack18 import load_consensus,STREAMS
from score18 import _pair_rank,_query_metrics
def run():
 s,ctrl,g,obj,receipt=query('prot0',True)
 z=load_consensus(s,receipt['source'])
 o=observations(s)
 axis=sm.read(REG/'full/axis.npz','acc')['acc']
 w=(s.y==1)&(axis[s.t]=='P03951')
 ok=(level(s.n,s.q[w])==0)&(level(s.n,s.q[s.y==1])>0)
 dest=OUT/s.name/'utility.tsv'
 rows=[]
 for method in STREAMS:
  ids=z[method+'_ids'];values=z[method+'_score']
  baseline=diagnostic(s,ids,_pair_rank(g['nominees'],s.q[s.scopes['held_only']],s.t[s.scopes['held_only']]),s.name,method)
  print(method,round(baseline['AP10'],6),baseline['10_actives'],baseline['10_weak'],baseline['10_outside160'])
  if method in ('distinct','high','primary'):continue
  for source in ('depth_four','corrected'):
   result={};base=ctrl[source]
   for i in range(0,s.n,1024):
    sl=slice(i,i+1024)
    out=advocate(base[sl],s.direct,g['u'][sl],g['c'][sl],ids[sl],values[sl],g['v'][sl])
    if not result:result={k:np.empty((s.n,10),'i2')for k in out}
    for k,v in out.items():result[k][sl]=v
   first=_pair_rank(base,s.q,s.t)
   old=_query_metrics(s.n,s.q,s.y,first)
   for k,a in result.items():
    r=_pair_rank(a,s.q,s.t)
    ma=_query_metrics(s.n,s.q,s.y,r)
    delta=(r>0).astype('i1')-(first>0)
    res=metrics0(s,a,o)
    rows.append(dict(source=source,variant=method,policy=k,**res,
          other=int(delta[(s.y==1)&~w].sum()),largest=int(delta[w].sum()),delta=np.mean(ma['map10_all'][ok]-old['map10_all'][ok])))
   del result;gc.collect()
  marker(method)
 tsv(dest,rows)
 sm.dump(dest.with_suffix('.json'),dict(inputs=receipt,source=sm.sha(OUT/s.name/'consensus.json'),result=sm.sha(dest),
    code={k:sm.sha(H/k)for k in ('partner_utility18.py','partner_utility_test18.py','partner_pack18.py','partner_stack18.py')}))
 df=pd.DataFrame(rows)
 show='source variant policy map10 A W DA TA dual other largest delta'.split()
 for metric in ('map10','delta','other','A'):
  print(df.nlargest(5,metric)[show].round(6).to_string(index=False))
if __name__=='__main__':run()
