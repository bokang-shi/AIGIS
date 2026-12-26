"""Unattainable query-mismatched controls. No shuffling is used in delivery."""
from impact import *
REPLICATES=64
SEED=321026
def layout(mask,known,queue):
 n=len(mask)
 k=np.flatnonzero(np.ones(n,bool))
 p=mask.cumsum(1)-1;r=(~mask).cumsum(1)-1
 return np.where(mask,live.take(queue[k,mask.sum(1)],p),live.take(known,r))
def evaluate(t,z):
 m=z[t.q]==t.t[:,None];active=m.any(1)&t.pos;weak=m.any(1)&t.weak
 rows,j=np.nonzero(m&t.pos[:,None]);flags=np.zeros(z.shape,'i1');flags[t.q[rows],j]=1
 score=(flags.cumsum(1)*flags)/np.arange(1.,11.)
 ap=score.sum(1)/t.n.clip(min=1)
 return np.array([ap[t.query].mean(),float(active.sum()),float(weak.sum()),float(flags[t.query,0].mean())])
def assess_name(a,u,r):
 t=a.t;s=a.ix
 known=u.x['known'];reference=u.rows[SELECT][s]
 lane=~known[reference];counts=lane.sum(1);q=u.px[s];direct=u.rows['direct'][s]
 c.same(layout(lane,direct,q),reference)
 base=evaluate(t,reference);z=r.evaluate(t,reference,reference)
 keys=('map10','active','weak','hit1')
 np.testing.assert_allclose(base,np.array([z.r[k]for k in keys]),atol=1.e-12)
 results={}
 rng=np.random.default_rng(SEED)
 groups=[np.flatnonzero(counts==k)for k in range(11)]
 original=np.arange(len(s));sort=np.sort(reference)
 for mode in ('composition','fixed_members'):
  acc=[]
  for i in range(REPLICATES):
   if mode=='composition':idx=rng.permutation(len(s))
   else:
    idx=original.copy()
    for g in groups:idx[g]=rng.permutation(g)
    c.same(counts,counts[idx])
   x=layout(lane[idx],direct,q)
   c.same((~known[x]).sum(0),lane.sum(0))
   if mode=='fixed_members':c.same(np.sort(x),sort)
   point=evaluate(t,x)
   acc.append(point)
  vals=np.asarray(acc);delta=base[None]-vals
  if mode=='fixed_members':c.insist((delta[:,1:3]==0).all(),'membership drift')
  info={k:dict(actual=float(base[j]),null=summarize(vals[:,j]),mean_gap=float(delta[:,j].mean()),
      shuffled_ge=int((vals[:,j]>=base[j]).sum()))for j,k in enumerate(keys)}
  c.stamp(a.name,mode,info['map10'])
  results[mode]=info
 return dict(identity=r.signature(a.d),controls=results)
def main():
 u=light();r=qcap.imports();outputs={}
 for name in PANELS:outputs[name]=assess_name(signed(r,u,name),u,r)
 out=OUT/'null.json'
 c.write(out,dict(roles=PORTABLE,source=c.sha(CODE_UNION/'impact.py'),code=c.sha(Path(__file__)),
   trials=REPLICATES,random_seed=SEED,results=outputs))
 c.stamp('done',c.sha(out))
if __name__=='__main__':main()

