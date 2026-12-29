"""Query-only projection. No outcomes used. Return addresses for unordered pairs.

All permitted competition subsets are known prior forecasts or teacher
nominations. They govern storage only. One pair's raw forecast is independent
of all other nominations and of any other query.
"""
from sources import *
WIDTH=14
SEED=410336
UPDATES=3
def slate():
 assert sha(DESIGN)==DECLARATION and sha(ROSTER)==EPDECL
 doc=json.loads(DESIGN.read_text())
 x=read(checked(PANEL,doc['files'][PANEL.name]))
 assert doc['reported_outcomes_used']==0
 for k,v in x.items():assert digest(v)==doc['fields'][k]
 old,ids=references();p=old['observed__enter']
 assert digest(p)=='a03e6981c2bd6c36b451d6ce3dfe54180226cbbe4e01602d9e229a1754a8f08e'
 ok=read(checked(ABSTAIN,VETO),'accepted')['accepted'];assert (~ok).sum()==92 and (ok<=x['safe']).all()
 for k in range(4):
  v=x[f'slate{k}'];ii=(x['fold']==k)&ok
  assert np.all(v[ok,:WIDTH]>=0)
  projected=np.where(v>=0,x['eligible'][v],-1)
  np.testing.assert_array_equal(np.sort(projected[ii],axis=1),np.sort(ids[ii],axis=1))
  assert np.intersect1d(x['groups'][ii],x['groups'][x['fold']!=k]).size==0
 return x,p,ids,ok
def access(z):
 x,p,ids,ok=slate()
 positions=np.arange(N,dtype='i4')[:,None]
 active=np.concatenate([p,*[x['eligible'][x[f'slate{k}'][:,:WIDTH]]for k in range(4)]],axis=1).astype('i4')
 codes=np.unique((positions*TGT+active)[ok])
 counts=np.bincount(codes//TGT,minlength=N)
 loc=np.r_[0,counts.cumsum()]
 assert np.all(counts[ok]>=WIDTH)and np.all(counts[~ok]==0)
 idx=np.full(TGT*TGT,-1,'i4');idx[z['pair']]=np.arange(len(z['pair']),dtype='i4')
 result=[];fraction=0;all_slots=0
 for n in np.unique(counts[ok]):
  row=np.flatnonzero(counts==n)
  i,j=np.triu_indices(n,1);ii=loc[row,None]
  a=codes[ii+i]%TGT;b=codes[ii+j]%TGT
  assert (a<b).all()
  t=idx[a*TGT+b];r,c=np.where(t>=0)
  result.append(t[r,c].astype('i8')*N+row[r])
  fraction+=len(r);all_slots+=t.size
 q=np.sort(np.concatenate(result))
 assert np.all(np.diff(q)>0)
 ptr=np.r_[0,np.bincount(q//N,minlength=len(z['pair'])).cumsum()].astype('i4')
 projected=(q%N).astype('i4')
 proof=dict(accepted=ok.sum(),addresses=len(codes),private_requests=len(q),eligible_pairs=all_slots,
            active_pairs=int(np.sum(np.diff(ptr)>0)),comparisons=int(np.diff(ptr)@z['observations'].astype('i8')),
            slate=sha(PANEL),slate_certificate=sha(DESIGN),prior=digest(p),exclusions=sha(ABSTAIN),
            offsets=digest(ptr),projected=digest(projected),width=WIDTH)
 return ptr,projected,proof
def permute(d):
 # Every permutation keeps receptor pair, paper, endpoint class, dose
 # availability and the breadth stratum. No inaccessible sign is imputed.
 width=np.searchsorted([2,6,16],d['width'])
 site=(2*width+d['exact']).astype('i4')
 p=d['pair'];s=d['study'];y=d['sign'];m=len(y)
 z=np.lexsort((site,s,p));c=np.r_[0,np.flatnonzero((np.diff(p[z])!=0)|(np.diff(s[z])!=0)|(np.diff(site[z])!=0))+1]
 lengths=np.diff(np.r_[c,m])
 labels=np.empty(m,'i4');labels[z]=np.repeat(np.arange(len(c),dtype='i4'),lengths)
 orders=[];stats=[]
 for k in range(UPDATES):
  rng=np.random.default_rng(SEED+k)
  u=np.lexsort((rng.random(m),labels))
  version=np.empty_like(u)
  next0=np.arange(m)+1;next0[c+lengths-1]=c
  version[u]=u[next0]
  assert np.array_equal(labels[version],labels)and np.array_equal(np.sort(version),np.arange(m))
  assert np.array_equal(np.bincount(labels*4+y),np.bincount(labels*4+y[version]))
  assert np.array_equal(d['exact'][version],d['exact'])
  obs=version!=np.arange(m)
  assert int(obs.sum())==int(lengths[lengths>=2].sum())
  assert np.all(d['alias'][obs]!=d['alias'][version[obs]])
  stats.append(dict(seed=SEED+k,moved=int(obs.sum()),different_sign=int(np.sum(y[version]!=y)),order=digest(version.astype('i4'))))
  orders.append(version.astype('i4'))
 return np.ascontiguousarray(np.column_stack(orders)),stats
def main():
 d,z=verify();ptr,proj,proof=access(z);swaps,stats=permute(d)
 print(proof,stats[0],host(),nbytes())
if __name__=='__main__':main()
