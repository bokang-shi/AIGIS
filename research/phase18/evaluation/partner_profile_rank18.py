"""Exploratory readout of omitted historical partner proposals on prot0."""
from partner_stack18 import *
from score18 import _pair_rank
def profile():
 s,ctrl,g,obj,proof=query('prot0',True)
 n=s.n
 value=ctrl['depth_four']
 base=_pair_rank(value,s.q,s.t)
 covered=base>0
 transfer=~s.direct[s.t]
 axis=sm.read(REG/'full/axis.npz','acc')['acc']
 held=~s.direct[value]
 rows=[]
 c=g['c'].astype('f')
 best=(.8*c[...,0]*c[...,1]+.2*c[...,2]).max(2)
 r=extract(s,g,obj,proof,'dominant',first=True)
 u=extract(s,g,obj,proof,'dominant')
 hist=extract(s,g,obj,proof,'historical',first=True)
 hmix=extract(s,g,obj,proof,'historical')
 more=extract(s,g,obj,proof,'untrained',first=True)
 other=extract(s,g,obj,proof,'popular')
 reference=_pair_rank(g['nominees'],s.q,s.t)
 # Profile only measured missed pairs, with explicit denominator and gaps.
 bank=obj.d[g['driver']]
 driver=g['v'][:,0].astype('f')
 active=s.y==1
 labels={'anchor':bank,'first_direct':g['u'][:,0,0],'first_transfer':g['u'][:,1,0]}
 dat=pd.DataFrame(dict(q=s.q,t=s.t,y=s.y,target=axis[s.t],base=base,receipt=reference))
 for k,v in labels.items():dat[k]=axis[v[s.q]]
 dat['chemical']=driver[s.q,0]**2;dat['positive']=driver[s.q,4]
 dat['D']=best[s.q,0];dat['T']=best[s.q,1]
 dat['new']=reference==0
 for key,panel in zip(('r','u','hist','hmix','more','other'),(r,u,hist,hmix,more,other)):
  rank=_pair_rank(panel[0],s.q,s.t);dat[key]=rank
  dat[key+'_score']=np.where(rank>0,panel[1][s.q,(rank-1).clip(0)],np.nan)
 sub=dat.loc[transfer&~covered].copy()
 for method in ('r','u','hist','more'):
  subset=sub[sub[method].between(1,10)]
  print(method,len(subset))
  agg=subset.groupby(['target','anchor']).agg(
      size=('y','size'),active=('y','sum'),D=('D','mean'),T=('T','mean'),chem=('chemical','mean'),positive=('positive','mean'),
      r=('r','mean'),u=('u','mean'),hist=('hist','mean'),hmix=('hmix','mean'),
      sign=('r_score','mean'),score=('u_score','mean'),prior=('hist_score','mean'),without=('new','sum')).nlargest(15,'active').reset_index()
  for j in agg.to_dict('records'):rows.append(dict(method=method,**j))
  print(agg.head(7).round(3).to_string(index=False))
  x=subset.groupby(method).agg(active=('y','sum'),total=('y','size'),T=('T','mean'),D=('D','mean'))
  print(x.round(3).T.to_string())
 tsv(OUT/'prot0/rankorder.tsv',rows)
if __name__=='__main__':profile()
