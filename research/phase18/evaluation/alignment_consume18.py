"""Independent checks and bounded consumption of temporal alignment evidence."""
from alignment_ceiling18 import *
from alignment_batch18 import WORK,FIELDS_CACHED,filenames,common
from alignment_runtime18 import SCORES,decode
from alignment_candidates18 import PRIOR,DIRECT,FIELDS,pure
from alignment_batch18 import PLAN
from alignment_series18 import Series
HISTORY=ROOT/'remote/publication/results/alignment_common'
ARTIFACT=CACHE/'receipts.json'
CONSUMER=CACHE/'batch_check.json'
ORDER={'single':'specific_2_paired','joint':'full_specific_rescue_2_paired'}
def attach(d):
 out={};name=d.name
 files={}
 for label,alias in ORDER.items():
  file=ROOT/f'publication/results/offer_orders/{name}/{alias}.npz'
  z=read(gate(file,f'offer_assess_{name}_{alias}',files),'origin','refine','sparing','confidence')
  sm.same(z.pop('origin'),d.ix)
  assert np.isfinite(z['confidence']).all()
  for k in ('refine','sparing'):
   assert z[k].shape==(len(d.ix),10)and d.s.direct[z[k]].all()and(np.diff(np.sort(z[k],axis=1),axis=1)>0).all()
  out.update({label+'_'+k:v for k,v in z.items()})
 d.anchors=out;d.offer_files=files
 return d

def history():
 z=committed(LOCK);meta0,fit=common(CACHE,z['packet'])
 assert fit['inputs']['name']=='common'and meta0['history']['donors']<=1593
 v=read(CACHE/'historical.npz','group','degree','mapping','donor','paired','start','exposure','frequency')
 g=v['group'];active=np.flatnonzero(v['degree']>0)
 sm.same(v['donor'],active)
 assert len(active)==meta0['history']['donors']
 sm.same(np.flatnonzero(g==2),np.sort(v['mapping']))
 avail=np.ones(len(g),bool);avail[v['mapping']]=v['degree']>0
 both=np.zeros(len(g),bool)
 both[v['mapping'][active]]=np.maximum.reduceat(v['paired'],v['start'])
 return z,g,avail,both,v['exposure'],v['frequency']

def bind(folder,record,slot,origin,ids,group,avail,z,root_lock=LOCK):
 name,method,j,total=record
 h=np.array_split(np.arange(len(origin),dtype='i4'),total)[j]
 f,r=filenames(folder,slot);m=meta(r)
 assert m['job']!='local'and m['slot']==slot and m['part']==j and m['partitions']==total and m['rows']==len(h)
 assert m['origin']==residue(origin[h])and m['ids']==residue(ids[h])
 assert m['batch_change']<1.e-4 and m['comparison']<1.e-4 and m['bytes']==f.stat().st_size
 signature=digest(f)
 assert m['files'][f.relative_to(folder).as_posix()]==signature
 w=read(f);direct=method=='direct'
 assert bool(m['direct'])==direct
 assert list(w['fields'])==list(FIELDS_CACHED)
 for key,b in [('axis',AXIS),('guard',GUARD),('plan',root_lock),('packet',z['packet']),('panel',name),('method',method)]:
  assert m[key]==str(w[key])==b,key
 sm.same(w['index'],h);sm.same(w['origin'],origin[h]);sm.same(w['ids'],ids[h])
 assert ((group[w['ids']]==2)==direct).all()
 assert w['scores'].shape==(*ids[h].shape,len(SCORES))and w['scores'].dtype==np.int8
 assert residue(w['scores'])==m['scores']and residue(w['observed'])==m['mask']
 assert (residue(w['own'])if direct else None)==m['own']
 assert w['observed'].dtype==bool and w['own'].dtype==np.float16 and np.isfinite(w['own']).all()
 assert w['own'].shape==(*ids[h].shape,4 if direct else 0)
 sm.same(w['observed'],avail[ids[h]])
 assert not w['scores'][~w['observed']].any()and not w['own'][~w['observed']].any()
 assert int((~w['observed']).sum())==m['skipped']
 sm.same(np.sum(np.abs(w['scores'])==127,axis=(0,1)),m['clipped'])
 row=dict(panel=name,method=method,part=j,slot=slot,rows=len(h),count=w['ids'].size,missing=m['skipped'],
   digest=signature,journal=digest(r),job=m['job'],elapsed=m['elapsed'],bytes=m['bytes'],drift=m['batch_change'],
   parity=m['comparison'],clipped=sum(m['clipped']),kernel=m['kernel'])
 return row,w

def obtain(name,kind):
 cfg,g,avail,both,prior,freq=history()
 assert any(q[:2]==(name,kind)for q in WORK)
 origin,ids=open_inputs(cfg,name,kind)
 n,k=ids.shape
 packed=np.empty((n,k,len(SCORES)),'i1')
 direct=np.empty((n,k,4 if kind=='direct'else 0),'f2')
 rows=[]
 for slot,record in enumerate(WORK,1):
  if record[:2]!=(name,kind):continue
  row,w=bind(HISTORY,record,slot,origin,ids,g,avail,cfg)
  rows.append(row);packed[w['index']]=w['scores'];direct[w['index']]=w['own']
  del w
 assert sum(v['rows']for v in rows)==n and len({z['kernel']for z in rows})==1
 return SimpleNamespace(name=name,method=kind,origin=origin,ids=ids,packed=packed,direct=direct,records=rows,
    group=g,avail=avail,both=both,exposure=prior,frequency=freq)

def column(pool,rows):
 ids=pool.ids[rows].astype('i4')
 known=pool.group[ids]==2
 x=np.zeros((*ids.shape,len(FIELDS)),'f')
 x[:,:,:8]=decode(pool.packed[rows])
 if pool.method=='direct':x[:,:,8:12]=pool.direct[rows]
 x[:,:,12]=pool.both[ids]
 x[:,:,13]=pool.exposure[ids]
 x[:,:,14]=pool.frequency[ids]
 x[:,:,15]=1.;x[:,:,16]=pool.group[ids]==1
 x[:,:,17]=known
 x[:,:,18]=known&pool.avail[ids]
 x[:,:,19]=pool.avail[ids]
 return ids,x

def independently():
 proof=[]
 for name in PANELS:
  d=attach(materials(name));marker(name,'assessing batches')
  for k in (('direct','shared','time_conditional')if name=='offaxis'else('direct',)):
   p=obtain(name,k)
   sm.same(p.origin,d.ix);sm.same(p.group==2,d.s.direct)
   sm.same(p.ids,d.direct if k=='direct'else d.timeline[k])
   ids,x=column(p,slice(0,100))
   assert all(np.isfinite(q).all()for q in pure(x).values())
   proof+=p.records
   del p;gc.collect()
  del d;gc.collect()
 assert len(proof)==9 and len({z['kernel']for z in proof})==1
 proof0=dict(plan=LOCK,packet=meta(PLAN)['packet'],code=digest(HERE/'alignment_consume18.py'),rows=proof)
 if CONSUMER.exists():assert meta(CONSUMER)==proof0
 else:sm.dump(CONSUMER,proof0)
 marker('verified',len(proof),sum(z['count']for z in proof),sum(z['missing']for z in proof),digest(CONSUMER))
if __name__=='__main__':independently()
