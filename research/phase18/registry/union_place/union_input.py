"""Rebuild the exact independent conditional queue, direct tiers and roster without outcomes."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys,os,hashlib,json,shutil,time
import numpy as np
CODE_UNION=Path(__file__).resolve().parent
PKG=CODE_UNION.parent/'panel_placement'
BASE=CODE_UNION.parent.parent
sys.path.insert(0,str(PKG))
import contract as c
ROOT=c.A;REG=ROOT/'registry';OUT=REG/'union_place'
OUT.mkdir(parents=True,exist_ok=True)
SOURCES=ROOT/'publication/results'
REAL=ROOT/'evaluation/broad_joint'
ORDER=c.ORDERS
PANELS=('offaxis','supported_late')
ALIGNED='094c86884bee304f2c815f2a8f4c0bc7b1c395722e3a83d23ce5060fb0e08aab'
PRESS='dd5fe60a9a80073403e02970f19c5d6b0db971a98203a065064703834bce30f4'
AX=c.AX
PINS={
 'registration.npz':'ce287d5b6f15889c9f10d92136c3643cdab012711f4848dacd1d161ba7e8a894',
 'local.npz':'9c8c2d7a1c81b6d44575933e01246afb574168184b1349692254eddb455c7612',
 'slate_offaxis.npz':'dae39f0d08961af9762eb5dc3c68c68210cfc57de60fcedffc6e35b7ca821eb3',
 'slate_supported_late.npz':'2a9376d15eec8b3c6981b97c080d1270e2c3c460eab665d3f4383e4369d2c3ad',
 'historical.npz':'61d5ab3a45660bd8fd17b13b8808de6b9bb761d5b24bea791616c634fed9bd44',
 'special_offaxis':'1ffc38db1cc997d959ddbe2be2ea86e76278cfc4987b6a7c87d8edabff7b78ae',
 'special_supported_late':'7c55b3ebaa4ad8e1c2b7d2ffc74e7f7efe56c835cc83a9f7d473d849e856f9cb',
 'portfolio_service18.py':'3def76f3b38debf0879c4d3709850e02762d83a86bba771474f6296b5e7a391a',
 'portfolio18.py':'e023f1badaac228a28c4410b2b548219f59f29b401d87aaadcd64d1634c16a47',
 'rank_value_policy18.py':'126eb82071beccb44cee33b28c9de138204e992916daa8616d0542b0096f5b99'}
def protected(p,k=None):return c.pinned(p,PINS[k or p.name])
def config():
 release=c.item(c.pinned(REG/'panel_placement/DELIVERY.json',PRESS))
 c.pinned(PKG/'contract.py',release['files']['code/panel_placement/contract.py']['sha256'])
 return dict(archived=PRESS,panel=ALIGNED,market=c.SHA['market'],axis=AX,sources=PINS,code=c.sha(Path(__file__)))
def archiver():
 sys.path.insert(0,str(BASE/'engine'))
 for name in ('portfolio_service18','portfolio18','rank_value_policy18'):
  protected(BASE/'engine'/(name+'.py'))
 import portfolio_service18 as service
 return service
def index():
 c.pinned(REG/'panel_placement/role_shift/aligned.npz',ALIGNED)
 return c.read(REG/'panel_placement/role_shift/aligned.npz','arm','origin','known','compatible','legacy','safe','matches','supplement',
       'priority','response','refine','sure_head','early_head','sure_pair','sure_full','early_strict')
def join(k,x,h,v,market,known,provider):
 order=x['origin'];name=SOURCES/'offer_orders'/k
 direct=c.subset(c.read(c.pinned(name/'full_specific_rescue_2_paired.npz','refine_'+k),'origin','confidence','refine','sparing'),order)
 specific=c.subset(c.read(protected(name/'specific_2_paired.npz','special_'+k),'origin','confidence','refine'),order)
 c.same(direct['refine'],x['refine'])
 body=c.subset(c.read(c.pinned(SOURCES/'cross_assay'/('integrated_'+k+'.npz')),'origin','strict_restricted'),order)
 views=c.subset(c.read(protected(SOURCES/'timeline'/('slate_'+k+'.npz')),'origin',*provider.portfolio.SOURCES,'closed_reverse'),order)
 views.pop('origin')
 views={g:q[:,:12]for g,q in views.items()};views.update(v)
 for z in views.values():c.insist(z.min()>=0 and z.max()<c.N and not known[z].any())
 anchors=dict(sure=market['sure'],minimal_first=market['minimal_first'])
 rows={};tests=0
 for j in range(0,len(order),640):
  sel=slice(j,j+640);left={t:w[sel]for t,w in anchors.items()};right={t:w[sel]for t,w in views.items()}
  choices,packet=provider.select(left,right,h,known)
  for main,tag in zip(ORDER,('protected','explore')):
   c.same(market[main][sel],choices[tag]);tests+=choices[tag].size
  for field,val in packet.items():rows.setdefault(field,[]).append(val)
 raw={g:np.concatenate(z)for g,z in rows.items()}
 c.valid(raw['queue'],~known)
 test=np.array([4,2,0,4,len(order)-1])
 for pick in [test,test[:1]]:
  out,signal=provider.select({t:w[pick]for t,w in anchors.items()},{t:w[pick]for t,w in views.items()},h,known)
  c.same(raw['queue'][pick],signal['queue'])
 info=dict(confidence=direct['confidence'],specific_confidence=specific['confidence'],
       strict=body['strict_restricted'],specific=specific['refine'],sparing=direct['sparing'],queue=raw['queue'],
       early=raw['early'],switch=raw['alt'])
 for field in ('original','solo','standard','projection','shared','shared_static','time_conditional','time_interaction','biology','closed_shared'):
  info[field]=views[field]
 for field in ('strict','specific','sparing'):c.valid(info[field],known)
 c.stamp(k,'queue parity',tests,'alternative',int(raw['alt'].sum()))
 return info,tests
def main():
 proof=config();s=archiver()
 m=c.tables();x=index()
 known=m.known
 c.same(known,x['known']);c.same(m.compatible,x['compatible'])
 reg=c.read(protected(REAL/'registration.npz'),'sources','origin')
 old=c.read(protected(REAL/'first_study/local.npz'),'index','sources','axis_sha256','origin','solo','original')
 c.same(x['origin'],reg['origin']);c.same(x['arm'],reg['sources']==0)
 c.same(old['origin'],reg['origin']);c.same(old['sources'],reg['sources'])
 c.same(old['index'],np.arange(len(x['origin'])));c.insist(str(old['axis_sha256'])==AX)
 market=c.read(c.pinned(SOURCES/'market/selected.npz','market'),'origin','arm','sure','minimal_first',*ORDER)
 c.same(x['arm'],market['arm']);c.same(x['origin'],market['origin'])
 counts=c.read(protected(SOURCES/'spatial/historical.npz'),'site_counts','cover_standard_counts')
 history=[counts[k].sum(0)for k in ('site_counts','cover_standard_counts')]
 assets={k:market[k]for k in ORDER}
 assets['origin']=x['origin'];assets['arm']=x['arm']
 hits=0
 for k in PANELS:
  rows=x['arm']==(k=='offaxis')
  info,n=join(k,{f:x[f][rows]for f in ('origin','refine')},history,{f:old[f][rows]for f in ('original','solo')},
              {f:arr[rows]for f,arr in market.items()},known,s)
  hits+=n
  for lab,v in info.items():
   dtype='i2'if v.ndim==2 and v.dtype.kind in 'iu'else v.dtype
   if lab not in assets:assets[lab]=np.empty((len(rows),*v.shape[1:]),dtype=dtype)
   assets[lab][rows]=v;c.same(assets[lab][rows],v)
 c.insist(hits==955020)
 p=OUT/'inputs.npz';c.save(p,assets)
 j=p.with_suffix('.json')
 c.write(j,dict(inputs=proof,aligned=hits,data=c.sha(p),bytes=p.stat().st_size,fields=sorted(assets)))
 c.stamp('verified',c.sha(j),p.stat().st_size)
if __name__=='__main__':main()

