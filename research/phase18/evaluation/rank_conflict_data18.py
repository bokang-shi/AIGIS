"""Fixed-budget diagnostics for chemical, receiver and linked-teacher disagreements."""
from rank_contrasts18 import *
from rank_gate18 import direct_reorder

def signed(s,m,b,source):
 name=s.name
 evidence={}
 def bind(p,k):
  assert sha(p)==k
  evidence[p.parent.name+'/'+p.name]=k
  return p
 f=PUB/f'results/staged/{name}.npz'
 z=load(bind(f,m[name]['staged']),'chemical_combined','chemical_sharp','query_origin')
 sm.same(z['query_origin'],s.back)
 chem=PUB/f'results/admission/chem_{name}.npz'
 c=load(bind(chem,m[name]['chemistry']),'ids','features')
 path=PUB/f'results/staged/{name}_confidence.npz'
 for method,root in [('linked','routed_linked'),('omitted','routed_omitted')]:
  p=DEST/root/(name+'.npz');card=p.with_suffix('.json')
  d=sm.load(bind(card,source[method]))
  out=load(bind(p,d['predictions']),'priority','query_origin')
  sm.same(s.back,out['query_origin'])
  assert d['policy']==sha(H/'rank_role18.py')
  z[method]=out['priority']
  assert d['sources']['confidence']==sha(path)
 u=load(bind(path,d['sources']['confidence']),'union_ids','union_scores')
 y=u['union_ids']
 assert s.direct[y[:,0]].all() and not s.direct[y[:,1]].any()
 return dict(p=z['linked'],omit=z['omitted'],base=b,combined=z['chemical_combined'],sharp=z['chemical_sharp'],
   ids=c['ids'],v=c['features'],union=y,scores=u['union_scores'],known=s.direct),evidence

def data(n,m):
 s,ids,b=validated_roster(m,n)
 del ids
 receipt=sm.load(H/'role_sources.json')
 assert sha(H/'role_inputs.tsv')==receipt['results']['inputs']
 rows=pd.read_table(H/'role_inputs.tsv')
 signature=dict(zip(rows[rows.panel==n]['method'],rows[rows.panel==n]['receipt']))
 d,r=signed(s,m,b,signature)
 return s,d,r

def move(x,chemical,known):
 """Promote a chemical head, displacing the last direct nomination if needed."""
 hit=(x==chemical[:,0,None])
 d=known[x]
 last=d&(d.cumsum(1)==d.sum(1,keepdims=True))
 pop=np.where(hit.any(1)[:,None],hit,last)
 out=x.copy()
 use=d.any(1)
 out[use,0]=chemical[use,0]
 out[use,1:]=x[use][~pop[use]].reshape(-1,9)
 assert (known[x].sum(1)==known[out].sum(1)).all()
 assert (np.diff(np.sort(out,axis=1),axis=1)>0).all()
 return out

def investigate(s,a):
 p=a['p'];b=a['base'];chem=a['combined'];known=s.direct
 v=a['v'].astype('f');ids=a['ids']
 scores=a['scores'].astype('f')
 da,ta=(.8*scores[...,0]*scores[...,1]+.2*scores[...,2]).max(2).T
 n=s.n
 base={'priority':p,'breadth':b,'reorder':direct_reorder(p,chem,known),'head':move(p,chem,known),
   'chemical':chem,'first':move(p,ids,known),'sharp':move(p,a['sharp'],known)}
 scope=s.scopes[PRIMARY(s.name)]
 q=s.q[scope];y=s.y[scope]
 active=level(n,q[y==1])>0
 values={}
 for k,ranking in base.items():
  z=sc._pair_rank(ranking,q,s.t[scope])
  values[k]=sc._query_metrics(n,q,y,z)['map10_all']
 r=values['priority']
 top=chem[:,0];m=np.arange(n)
 agree=(top==a['sharp'][:,0])&(ids[:,0]==top)
 gap=v[:,0,0]**2-v[:,1,0]**2
 primary=(top==ids[:,0])
 support=(v[:,0,0]>.6)&(v[:,0,4]>.7)
 admitted=(p==top[:,None]).any(1)
 on=known[p[:,0]]
 masks=dict(all=np.ones(n,bool),close=v[:,0,13]>=.50,focal=v[:,0,14]>=.50,
  confident=support,empirical=da>.10,unfamiliar=ta>.03,linked=ta>da*.25,prior=known[b[:,0]],
  undercut=(v[:,0,2]>.75)&(v[:,0,5]>.7),flat=(v[:,0,4]>.7)&(v[:,0,6]>.7)&(v[:,0,5]>.7),
  dominant=gap>.35,agreement=agree,centered=primary,both=agree&support,novel=(v[:,0,13]<.40)&(v[:,0,15]<.2),
  large=v[:,0,3]>=1.20,sharp=top==a['sharp'][:,0],active=v[:,0,4]>.7,covered=admitted,
  shallow=(v[:,0,3]<1)&(v[:,0,4]<.5),corroborated=(a['omit'][:,0]==p[:,0]),unsettled=a['omit'][:,0]!=p[:,0],
  frequent=v[:,0,11]>.5,precise=v[:,0,9]>.8,selective=v[:,0,12]<.8)
 rows=[]
 for group,mask in [('direct',on&(top!=p[:,0])),('transfer',~on),('direct_equal',on&(top==p[:,0]))]:
  for k,z in masks.items():
   keep=active&mask&z
   if not keep.any():continue
   rows.append(dict(panel=s.name,where=group,rule=k,N=count(keep),ref=r[keep].mean(),delta=sum(keep)/count(active),
      **{name:float((v[keep]-r[keep]).sum())for name,v in values.items()if name!='priority'}))
 return rows

def main():
 m=signature();records=[]
 for n in ('prot0','family1',SUP,'offaxis'):
  s,d,r=data(n,m)
  records+=investigate(s,d)
  del s,d;gc.collect()
 tsv(DEST/'role_conflict_diagnostic.tsv',records)

if __name__=='__main__':main()
