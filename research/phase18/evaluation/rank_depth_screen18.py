"""Score the prot0 exploratory alternatives before freezing the second cohort."""
from rank_depth_data18 import *
from rank_depth_cues18 import full
from rank_depth_probe18 import proposals
from rank_guard_direction18 import components

def compact(s,d,x):
 base=d['corrected'];known=s.direct
 out={}
 for i in range(0,s.n,1536):
  sl=slice(i,i+1536)
  part=proposals(base[sl],known,{k:v[sl]for k,v in d.items()},{k:v[sl]for k,v in x.items()})
  if not out:out={k:np.empty((s.n,10),'i2')for k in part}
  assert set(out)==set(part)
  for k,v in part.items():out[k][sl]=v
 return out
def metrics0(s,v,o):
 hit=sc._pair_rank(v,s.q,s.t)
 t=sc._query_metrics(s.n,s.q,s.y,hit)
 active=s.y==1
 known=s.direct[s.t];top=hit>0
 both=components(s,o,v)
 return dict(positive=count(t['active']),A=count(active&top),W=count(~active&top),
     DA=count(active&known&top),DW=count(~active&known&top),
     TA=count(active&~known&top),TW=count(~active&~known&top),
     map10=t['map10_all'][t['active']>0].mean(),first=count(active&(hit==1)),
     targets=len(np.unique(s.t[active&~known&top])),
     dual=count(level(s.n,o.q,both['dual'])),badD=count(both['direct_bad']),badT=count(both['transfer_bad']))
def main():
 s,d,proof=panel_data('prot0',signature())
 x=full(d,s.direct)
 source=compact(s,d,x)
 report=[];o=observations(s)
 for key,v in {**{k:d[k]for k in ('teacher','corrected','breadth')},**source}.items():
  report.append(dict(panel=s.name,policy=key,**metrics0(s,v,o)))
 df=pd.DataFrame(report)
 tsv(DEST/'depth_probe.tsv',report)
 stamp(s.name,len(report))
 print(df.sort_values('map10',ascending=False).head(12).round(6).to_string(index=False))
if __name__=='__main__':main()
