from score_union import *
import freeze_leader as prereg
LEADS='294c7668a8124eb1842c76a31d5a40d74e92f9c2726d1913833c8d2727e958dc'
def upgraded():
 parent=c.item(c.pinned(OUT/'metrics.json',prereg.SOURCE))
 c.pinned(CODE_UNION/'score_union.py',parent['code'])
 c.insist(parent['semantic']==PR and parent['seal']==SEAL)
 u=raw()
 y=c.item(c.pinned(OUT/'leaders.json',LEADS));c.insist(y['inputs']==prereg.pin())
 seq=prereg.add(u.x)
 held=c.read(c.pinned(OUT/'leaders.npz',y['data']),'arm','origin','rarity',*prereg.STEPS,*y['proof'])
 c.same(held.pop('rarity'),seq)
 for k in ('arm','origin',*prereg.STEPS):c.same(u.x[k],held.pop(k))
 for k,digest in y['proof'].items():
  c.insist(k not in u.ids)
  c.insist(c.digest(live.take(u.bank,held[k]).astype('i2'))==digest)
 u.extra=tuple(held)
 u.ids.update(held);u.rarity=seq
 return u
def main():
 u=upgraded();r=qcap.imports()
 data={}
 for name in PANELS:
  a=signed(r,u,name)
  out={}
  for k in u.extra:out[k]=profile(r,a,u,k,role_order(u,a,k))
  data[name]=dict(identity=r.signature(a.d),cohort=a.t.summary,records=out)
  c.stamp('scored',name,len(out))
 p=OUT/'leader_metrics.json'
 c.write(p,dict(source=LEADS,code=c.sha(Path(__file__)),panels=data))
 c.stamp(c.sha(p))
 view(data)
if __name__=='__main__':main()

