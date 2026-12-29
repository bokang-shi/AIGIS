"""Exact matching of additional unsupported opportunities across providers.

A single row budget is the minimum of a specified cap and the number of
non-overlapping, non-padding proteins available to each predeclared provider.
Only the candidate lists and their signed order enter this decision.
"""
from slate_opportunity18 import *
from crossed_inputs18 import sha_array
SOURCES=('sequence','contact','order','random')
CAPS=(32,80,160)

def information_only(base,providers,T=AXIS):
 """Return eligible counts and within-new-list ranks, preserving each provider's ties."""
 n,k=base.shape
 assert all(p.shape==(n,k)for p in providers.values())
 ranks={key:np.empty((n,k),'u1') for key in providers}
 assert k<256
 for j in range(0,n,512):
  rows=slice(j,j+512);b=base[rows].astype('i4')
  check=np.zeros((len(b),T+1),bool);x=np.arange(len(b))[:,None]
  check[x,b]=True;check[:,-1]=True
  assert (check.sum(1)==k+1).all()
  for key,values in providers.items():
   v=values[rows].astype('i4')
   valid=~check[x,v]
   ranks[key][rows]=np.where(valid,valid.cumsum(1),0)
 available=np.stack([r.max(1)for r in ranks.values()],1)
 budget=available.min(1)
 return ranks,available,budget
def read_frozen(s,m):
 path=GEOMETRY/(m+'.npz');x=jread(path.with_suffix('.json'))
 src=jread(H/'opportunity_sources.json')
 assert src['axis']==FULL and src['guard']==GATE_SHA
 old=[v for v in src['signed']if v['panel']==s.name and v['source']==m]
 assert len(old)==1 and old[0]['signal']==s.source
 assert sha(path)==old[0]['sha'] and sha(path.with_suffix('.json'))==old[0]['receipt']
 key='ids'if m.startswith('slates/')else 'top'
 fields=load(path,key,'query_origin','axis_sha256','source_sha')
 req(fields['query_origin'],s.back)
 assert str(fields['axis_sha256'])==FULL and str(fields['source_sha'])==s.source
 assert x['fit']==s.details['fit']
 ids=fields[key];assert ids.shape==(s.n,160)
 return ids
def matrices(s):
 base=read_frozen(s,'slates/'+s.name)
 obs={k:read_frozen(s,('indicators/'+s.name if k=='contact'else 'controls/'+s.name+'_'+k))for k in SOURCES}
 rank0=rank(s,base,True)
 provider={k:rank(s,x,True,True)for k,x in obs.items()}
 new,available,matched=information_only(base,obs)
 positions={}
 for key,idx in provider.items():
  # A positive rank requires a valid ID and absence from the base.
  index=np.zeros(len(s.q),'i4')
  take=idx>0
  index[take]=new[key][s.q[take],idx[take]-1]
  req(index>0,take&(rank0==0))
  positions[key]=index
 return rank0,positions,available,matched

def analyze(name):
 s=build(name);first_rank,positions,available,budget=matrices(s)
 aa=assets()[1]['acc']
 summaries=[];controls=[]
 for group,ok in scopes(s,first(12,first_rank)).items():
  if group in ('both_banks','prior_prefix_positive'):continue
  q=s.q[ok];t=s.t[ok];y=s.y[ok];rows=np.unique(q)
  assert not s.direct[t].any()
  pos=y==1;neg=~pos
  labels=clusters(s,ok)[q]
  base=first_rank[ok]>0;old=level(AXIS,t[pos&base])>0
  for cap in CAPS:
   cuts=np.minimum(cap,budget)
   slots=int(cuts[rows].sum());rates={}
   stub=dict(panel=name,scope=group,cap=cap,queries=len(rows),A=count(pos),W=count(neg),base_A=count(base&pos),base_W=count(base&neg),
    base_proteins=count(old),added_positions=slots,mean_added=float(np.mean(cuts[rows])),full=count(cuts[rows]==cap),empty=count(cuts[rows]==0))
   for j,key in enumerate(SOURCES):
    p=positions[key][ok]
    hit=(p>0)&(p<=cuts[q]);assert not np.any(hit&base)
    rates[key]=hit
    more=level(AXIS,t[hit&pos]);weak=count(hit&neg)
    assert int(more.sum())==count(hit&pos)
    h=int(more.argmax())
    summaries.append(dict(**stub,source=key,mean_available=float(available[rows,j].mean()),
     added_A=int(more.sum()),added_W=weak,added_proteins=count((more>0)&~old),
     added_A_per_100k=safe(int(more.sum())*100000,slots),added_W_per_100k=safe(weak*100000,slots),
     lead=str(aa[h])if more[h]>0 else '',lead_gain=int(more[h]),added_A_without_lead=int(more.sum()-more[h])))
   report={'contact':('sequence','order','random'),'sequence':('random',)}
   for method,alternatives in report.items():
    for baseline in alternatives:
     z=dict(**stub,method=method,reference=baseline)
     diff=rates[method].astype('i4')-rates[baseline]
     for short,pick in [('A',pos),('W',neg)]:
      gap=diff[pick]
      h=level(AXIS,t[pick],gap)
      # The 80-slot cap is the primary comparison. Further caps are descriptive.
      if cap==80:
       lo,hi=sc._cluster_boot(gap[:,None],labels[pick],2400,26017)[:,0]
      else:lo=hi=np.nan
      z.update({short+'_'+k:v for k,v in dict(change=int(gap.sum()),rate=float(gap.mean()),lo=lo,hi=hi,
       up=count(h>0),down=count(h<0),change_without_largest=int(gap.sum()-h.max())).items()})
     controls.append(z)
 stamp(name,len(summaries),'matched nominations')
 return summaries,controls,dict(panel=name,source=s.source,axis=FULL,guard=GATE_SHA,query_origin=sha_array(s.back),
  opportunities=sha_array(available),common_budget=sha_array(budget),unmatched=sha(H/'opportunity_sources.json'))
def main():
 report=[];comparisons=[];sources=[]
 for name in DEVELOPMENT:
  a,b,c=analyze(name);report+=a;comparisons+=b;sources.append(c);gc.collect()
 sc._save(H/'opportunity_matched.tsv',report)
 sc._save(H/'opportunity_matched_controls.tsv',comparisons)
 logjson(H/'opportunity_matched_sources.json',dict(receipts=sources,code=sha(Path(__file__)),main_cap=80,controls=list(SOURCES),
  sizes=list(CAPS),scores=sha(H/'opportunity_matched.tsv'),paired=sha(H/'opportunity_matched_controls.tsv'),
  statement='Each query contributes identical new, unsupported and distinct protein counts to all four providers.'))
if __name__=='__main__':main()
