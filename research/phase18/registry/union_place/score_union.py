"""Assess the fixed union and a within-admission semantic ordering on approved labels."""
from freeze_union import *
import capacity as qcap
SEAL='b4c34558148ad74528588a1eec0959ef9ad10a91b9d2e65bfd8537019d4a496c'
PR='13e270cfcb82c000e7f9a391bb7c30945d8abf8c4106c1b1d4ec0ab4221311d5'
ANCHORS=(*ORDER,'sure_head','early_head','sure_pair','sure_full','early_strict')
def raw():
 lock=c.item(c.pinned(OUT/'frozen.json',SEAL))
 c.insist(lock['inputs']==here(),'sealed historical method')
 x=load()
 bank=table(x)
 roster=c.read(protected(REAL/'registration.npz'),'origin','sources','first','strict','novel')
 sem=c.read(c.pinned(REAL/'rarity/prefix.npz',PR),'origin','arm','queue','local_deadline')
 c.same(x['arm'],roster['sources']==0)
 for s in (roster,sem):c.same(x['origin'],s['origin'])
 for k in ('arm','queue'):c.same(x[k],sem[k])
 px=sem['local_deadline']
 for count in range(11):
  c.insist((px[:,count,count:]==-1).all())
  c.same(np.sort(x['queue'][:,:count]),np.sort(px[:,count,:count]))
 ids=c.read(c.pinned(OUT/'frozen.npz',lock['data']),'arm','origin',*lock['coverage'])
 d=c.read(c.pinned(OUT/'diagnostics.npz',lock['diagnostics']),'arm','origin','union','n_service','lead_coverage','agreement','spread','outside','lead_history','vote')
 for z in (d,ids):
  for k in ('arm','origin'):c.same(z.pop(k),x[k])
 for k,meta in lock['coverage'].items():
  c.insist(c.digest(live.take(bank,ids[k]).astype('i2'))==meta['ids'])
 c.insist(int(roster['strict'].sum())==23848)
 return NS(x=x,ids=ids,diagnostics=d,px=px,bank=bank,roster=roster)
def signed(r,u,name):
 s=r.surface(name);d=r.evidence(s)
 ix=np.flatnonzero(u.x['arm']==(name=='offaxis'));c.same(u.x['origin'][ix],s.ids)
 c.insist((u.x['known'][d.t]==(name=='supported_late')).all())
 t=r.truthrow(d,d.keep['all'])
 c.insist([int(t.query.sum()),int(t.pos.sum()),int(t.weak.sum())]==([1930,1977,740]if name=='offaxis'else[38046,43699,10379]))
 acc=c.read(c.pinned(REG/'full/axis.npz'),'acc')['acc']
 q=t.query
 masks=dict(all=q,forward=q&u.roster['strict'][ix],novel=q&u.roster['novel'][ix],earlier=q&(u.roster['first'][ix]==2024),
      unmapped=q&~u.diagnostics['lead_coverage'][ix],single=q&(t.n==1),multi=q&(t.n>1))
 if name=='offaxis':
  without=q.copy();without[t.q[acc[t.t]=='Q08211']]=False
  c.insist(without.sum()==1261)
  masks.update(without=without,forward_without=without&u.roster['strict'][ix])
 return NS(surface=s,ix=ix,d=d,t=t,acc=acc,name=name,masks=masks)
def role_order(u,a,key):
 if key in ANCHORS:return u.x[key][a.ix]
 return live.take(u.bank[a.ix],u.ids[key][a.ix])
def semantic(u,a,order):
 gate=~u.x['known'][order];count=gate.sum(1)
 ix=np.arange(10)[None,:]<count[:,None]
 c.same(order[gate],u.x['queue'][a.ix][ix])
 new=order.copy();new[gate]=u.px[a.ix,count][ix]
 c.same(np.sort(order),np.sort(new));c.same(gate,~u.x['known'][new])
 return new
def profile(r,a,u,key,order,base=None):
 if base is None:base=u.x[ORDER[0]][a.ix]
 z=r.evaluate(a.t,order,base);sup=u.x['known'][order]
 group={k:float(z.ap[v].mean())for k,v in a.masks.items()if v.any()}
 report={'scores':z.r,'subgroup':group,'positive':{k:int(v.sum())for k,v in a.masks.items()},
         'supported':dict(lead=int(sup[:,0].sum()),slots=int(sup.sum()),only=int(sup.all(1).sum()),
                          mixed=int((sup.any(1)&~sup.all(1)).sum()),curve=np.bincount(sup.sum(1),minlength=11).tolist())}
 if a.name=='offaxis':
  other=semantic(u,a,order)
  z2=r.evaluate(a.t,other,base)
  c.same(z.active,z2.active);c.same(z.weak,z2.weak)
  report['rare']=z2.r;report['rare_subgroup']={k:float(z2.ap[v].mean())for k,v in a.masks.items()if v.any()}
 return report
def measure():
 u=raw();r=qcap.imports()
 all_scores={}
 for name in PANELS:
  a=signed(r,u,name)
  records={}
  for k in (*ANCHORS,*u.ids):
   records[k]=profile(r,a,u,k,role_order(u,a,k))
  target=[.203293,.299911]if name==PANELS[0]else[.628552,.605889]
  for k,v in zip(ORDER,target):c.insist(abs(records[k]['scores']['map10']-v)<1.e-6)
  if name==PANELS[1]:c.insist(abs(records['direct__refine']['scores']['map10']-.654687)<1.e-6)
  all_scores[name]=dict(identity=r.signature(a.d),cohort=a.t.summary,records=records)
  c.stamp('complete',name,a.t.summary)
 out=OUT/'metrics.json'
 c.write(out,dict(seal=SEAL,semantic=PR,code=c.sha(Path(__file__)),panels=all_scores))
 c.stamp(c.sha(out))
 view(all_scores)
def view(rows):
 u,f=[rows[k]['records']for k in PANELS]
 print('method direct U raw U semantic U fwd U no-Q wDirect wU')
 for k,v in f.items():
  e=u[k]
  print(k,' '.join('%.5f'%w for w in [v['scores']['map10'],e['scores']['map10'],e['rare']['map10'],
    e['rare_subgroup']['forward'],e['rare_subgroup']['without']]),v['scores']['weak'],e['scores']['weak'])
if __name__=='__main__':measure()

