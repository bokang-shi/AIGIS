"""Reconstruct the registered molecular-study graph. Uses historical labels only."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'independent'
sys.path.insert(0,str(BASE))
from core19 import *
from profiles_register19 import FIELDS,X16,C15
from profiles_packet19 import IDENTITY
from program_history19 import HISTORY
ASSETS=WORK.parent/'study_series'
MEMO=HERE/'evidence'
UPSTREAM='4fc1001cf0055808968160446a6351056c2d8080069cbd04b7d878f04101fea2'
FP=X16/'molecular/packed.npy'
RAW=LOCAL/'direction/direction18.npz'
COUNT=22216
def conf():
 return dict(history=HISTORY,molecules=FIELDS[FP],scope=FIELDS[RAW],core=UPSTREAM,registry=IDENTITY,
   design=sha(HERE/'CONTRACT.md'),builder=sha(HERE/'register19.py'),phases=['original','later'])
def switched(t,e,y,s,d):
 # Exact margins: preserve doc x target x source x outcome x endpoint.
 code=t.astype('i4')*8+e*4+y*2+s
 rng=np.random.default_rng(770091)
 order=np.lexsort((rng.random(len(code)),code))
 ordered=code[order]
 first=np.flatnonzero(np.r_[True,np.diff(ordered)!=0]);last=np.r_[first[1:],len(code)]-1
 next_id=np.roll(order,-1);next_id[last]=order[first]
 np.testing.assert_array_equal(code[order],code[next_id])
 dupe=np.empty_like(d);dupe[order]=d[next_id]
 for v in (d,dupe):
  assert v.min()==0 and v.max()+1==COUNT
 np.testing.assert_array_equal(np.sort(code.astype('i8')*COUNT+dupe),np.sort(code.astype('i8')*COUNT+d))
 assert (dupe!=d).sum()>100000
 return dupe
def fpcode(x):
 return np.array([hashlib.sha256(a).digest()for a in x],'V32')
def register():
 pin(BASE/'core19.py',UPSTREAM)
 v=read(pin(WORK/'profiles/identity.npz',IDENTITY),'veto','groups')
 a=read(pin(WORK/'profiles/late_inputs.npz',HISTORY),'q','fp','eligible','fold')
 x,_=roster();q=a['q']
 np.testing.assert_array_equal(q,np.flatnonzero(x['safe']))
 np.testing.assert_array_equal(x['eligible'],a['eligible']);np.testing.assert_array_equal(a['fold'],x['fold'][q])
 z=read(pin(RAW,FIELDS[RAW]),*['assay_'+k for k in ('lig','t','doc','source','year','e','y')])
 eligible=x['eligible']
 keep=~v['veto'][z['assay_lig']]&np.isin(z['assay_t'],eligible)
 i,t,docs,s,year,e,y=[w[keep]for w in z.values()]
 assert len(i)==841211 and np.nanmax(year)==2023 and np.isnan(year).sum()==5196
 ix,l=np.unique(i,return_inverse=True);l=l.ravel().astype('i4')
 assert len(ix)==477486 and min(ix)==0 and max(ix)==658359
 assert not np.intersect1d(v['groups'][ix],v['groups'][v['veto']]).size
 labels,dd=np.unique(docs,return_inverse=True);d=dd.ravel().astype('i4')
 assert len(labels)==COUNT and not np.intersect1d(d[s==0],d[s==1]).size
 assert np.isin([s,e,y],[0,1]).all()
 inv=np.full(T,-1,'i2');inv[eligible]=np.arange(len(eligible));t=inv[t]
 assert t.min()>=0
 # Count repeated local primary fingerprints only once in each article.
 packed=np.load(pin(FP,FIELDS[FP]),mmap_mode='r')
 fp=np.empty(len(ix),'V32')
 for lo in range(0,len(ix),8192):
  part=slice(lo,lo+8192);fp[part]=fpcode(packed[ix[part],0])
 keys,alias=np.unique(fp,return_inverse=True);alias=alias.ravel().astype('i4')
 assert len(keys)==448133
 protect=fpcode(read(WORK/'profiles/identity.npz','fp')['fp'][:,0])
 crossing=np.intersect1d(protect,keys)
 assert not crossing.size,('recheck identity',crossing.size)
 alt=switched(t,e,y,s,d)
 payload=dict(ix=ix,local=l,identity=alias,doc=d,exchange=alt,tag=t,endpoint=e,sign=y,source=s,date=year,
   query=q,eligible=eligible,fold=a['fold'],group=x['groups'][q])
 scans={}
 for name,arm in [('doc',d),('exchange',alt)]:
  pair=arm.astype('i8')*len(ix)+alias[l]
  td=arm.astype('i8')*S+t
  scans[name]=dict(events=len(arm),chemical_pairs=len(np.unique(pair)),target_pairs=len(np.unique(td)))
 path=ASSETS/'registration/data.npz'
 card=MEMO/'registered.json'
 if card.exists():
  r=json.loads(card.read_text());pin(path,r['file']);assert r['spec']==conf()
  for k,v in payload.items():assert r['fields'][k]==digest(v)
  log('reused',sha(card));return
 put(path,**payload)
 js(card,dict(spec=conf(),file=sha(path),fields={k:digest(v)for k,v in payload.items()},
    addresses=len(ix),chemistry=len(keys),documents=len(labels),query_overlap=crossing.size,queries=len(q),
    contacts=scans,exchanged=int((alt!=d).sum()),query_outcomes=0))
 log('registered',sha(card),scans,int((alt!=d).sum()))
def graph(check=True):
 card=MEMO/'registered.json';r=json.loads(card.read_text())
 assert r['spec']==conf()and r['query_outcomes']==0 and r['query_overlap']==0
 g=read(pin(ASSETS/'registration/data.npz',r['file']))
 if check:
  for k,v in g.items():assert digest(v)==r['fields'][k]
 return g,sha(card)
if __name__=='__main__':register()
