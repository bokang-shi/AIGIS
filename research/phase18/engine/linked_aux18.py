"""Independently dated supplementary and response channels, with shared ranks."""
from linked_search18 import *
PINS.update(load(HERE/'linked_second_sources18.json'))
PREFIX=['','outside/']
def branch(k,doc,year,j):
 prefix=PREFIX[j]
 def src(f,*cols):return reference(prefix+f,*cols)
 bank=load(file(DIRECT+prefix+'bank.json'))
 assert bank['axis']==str(read(file('registry/full/axis.npz'),'axis_sha256')['axis_sha256'])
 h=src('association')
 good=h['stable_sign']|((h['n_signed']==0)&~h['cp_pair']&~h['within_alias_conflict'])
 assert good.sum()==[66007,9387][j]
 assert not (good&(h['conflict']|h['cp_pair'])).any()
 assert np.array_equal(h['y'][good]>=0,h['stable_sign'][good])
 chem=src('chemistry');expected=src('expected')
 assert np.array_equal(expected['r2'][chem['roster']],chem['r2'])
 forms=np.concatenate([k['conn'],k['neutral']]);forms=np.unique(forms[forms!=b''])
 identity=np.isin(chem['raw'],forms)|np.isin(chem['neutral'],forms)
 radius=np.isin(chem['r2'],vector32(k['hfp']))
 shared=np.isin(expected['sc'][chem['roster']],vector32(k['scaffold'][k['scaffold']!=b'']))
 f=src('event_map','pair')['pair'];pub=src('eligible','doc')['doc']
 papers=np.zeros(len(good),bool)
 papers[f[(f>=0)&np.isin(pub,doc)]]=True
 before=good&(h['year']<=year)
 valid=before&~papers&~(identity|radius|shared)[h['q']]
 if year==2023:assert np.array_equal(valid,good)
 y=src('response');pairs=y['pair']
 for key in ('q','t'):assert np.array_equal(y[key],h[key][pairs])
 assert good[pairs].all()and np.all(h['y'][pairs]==-1)and (y['year']<=h['year'][pairs]).all()
 assert np.isin(y['response'],[0,1]).all()
 assert len(chem['r2'])==[194376,25476][j]
 verbose=dict(year=year,clean=int(good.sum()),prior=int(before.sum()),papers=int((before&papers).sum()),
  identity=int((before&identity[h['q']]).sum()),r2=int((before&radius[h['q']]).sum()),
  scaffold=int((before&shared[h['q']]).sum()),valid=int(valid.sum()))
 return h,y,good,valid,bank['accepted'],verbose
def dual(k,doc,year):
 a,r=reference('combined/association'),reference('combined/response')
 hit=np.zeros(len(a['q']),bool);resp=np.zeros(len(r['q']),bool);ep=np.zeros(len(hit),'i4')
 logs=[];proofs=[]
 for j in range(2):
  h,y,good,valid,proof,log=branch(k,doc,year,j)
  ix=a['branch']==j;iy=r['branch']==j
  z=a['local_pair'][ix]
  assert np.array_equal(z,np.flatnonzero(good))
  for key in ('t','y','n_binding','n_exact','year','stable_sign'):assert np.array_equal(a[key][ix],h[key][z])
  assert np.array_equal(a['q'][ix],h['q'][z]+194376*j)
  for key in ('t','pair','response','channel','year','n_exact'):assert np.array_equal(r[key][iy],y[key])
  assert np.array_equal(r['q'][iy],y['q']+194376*j)
  ep[ix]=h['ep'][z]
  hit[ix]=valid[z];resp[iy]=valid[y['pair']]
  logs.append(log);proofs.append(proof)
 payload=[]
 for src,mask,status,endpoint,binding in [(a,hit,a['y'],ep,a['n_binding']>0),(r,resp,r['response'],r['channel'],r['channel']==0)]:
  lig,q=np.unique(src['q'][mask],return_inverse=True);rec,t=np.unique(src['t'][mask],return_inverse=True)
  assert len(rec)>112 and np.all(src['year'][mask]<=year)
  payload.append(dict(lig=lig,rec=rec,q=q.ravel(),t=t.ravel(),sign=status[mask],ep=endpoint[mask],
    exact=src['n_exact'][mask]>0,binding=binding[mask],age=year-src['year'][mask]))
 stats=dict(year=year,filter=logs,panels=[dict(n=len(h['q']),molecules=len(h['lig']),receptors=len(h['rec']),
   positive=int((h['sign']==1).sum()),negative=int((h['sign']==0).sum())) for h in payload])
 return payload,proofs,stats
def getfp(ds,proofs):
 parts=[[],[]]
 for j,prefix in enumerate(PREFIX):
  f=O/'dates_plus'/prefix/'accepted.npy';assert sha(f)==proofs[j]
  b=np.load(f,allow_pickle=False,mmap_mode='r')
  assert b.shape==([194376,25476][j],5,256)and b.dtype==np.uint8
  for i,d in enumerate(ds):
   ids=d['lig'];parts[i].append(b[ids[(ids>=194376)==bool(j)]-194376*j])
 return [np.concatenate(x)for x in parts]
def auxpath(k):return O/'linked'/('aux_'+k+'.npz')
def auxprov():return {**provenance(),**{n:sha(HERE/n)for n in ['linked_aux18.py','linked_second_sources18.json']}}

def forecasts(fn,fp,hist,ds,ids):
 # Return two complete fields on the union, keeping independent order of each
 # supplement for reproducibility. Mask duplicate positions before ranking.
 def scan(j,roster):return search(fn,fp,hist[j],ds[j],roster)
 x,a=scan(0,ids);y,b=scan(1,ids)
 _,u=scan(0,np.column_stack([ids[:,:16],y[:,64:]]))
 _,v=scan(1,np.column_stack([ids[:,:16],x[:,64:]]))
 np.testing.assert_array_equal(u[:,:16],a[:,:16]);np.testing.assert_array_equal(v[:,:16],b[:,:16])
 return np.column_stack([x,y[:,64:]]),np.column_stack([a,u[:,16:64]]),np.column_stack([b[:,:64],v[:,16:64],b[:,64:]])
def one_aux(fn,k,probe):
 source=auxprov();name='linked_aux_'+k
 if not probe and (J/(name+'.json')).exists():assert verified(name)['program']==source;return
 t=time.time();fp,keys,doc,year,base=snapshots(k)
 ds,pr,stats=dual(keys,doc,year);hist=getfp(ds,pr);fp=np.ascontiguousarray(fp)
 ids=base['ids'];n=len(ids);sample=np.array([0,2,n-1,7,2,19])
 out=forecasts(fn,fp[sample],hist,ds,ids[sample])
 for i in range(2):reference_check(fp[sample[:2]],hist[i],ds[i],out[0][:2],out[i+1][:2])
 for a,b in zip(out,forecasts(fn,fp[:1],hist,ds,ids[:1])):
  np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],a[4])
 stamp('verified',k,n,stats,round(time.time()-t,2))
 if probe:
  s=time.time();forecasts(fn,fp[:256],hist,ds,ids[:256])
  stamp('pilot',k,256,round(time.time()-s,3));return
 checkpoint=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
 root=SCR/'linked_aux'/checkpoint[:16]/k
 y=np.empty((n,160),'i2');a=np.empty((n,160,30),'f2');b=np.empty_like(a)
 for i in range(0,n,1024):
  sl=slice(i,i+1024);f=root/f'{i}.npz'
  if f.exists():
   u=read(f);assert u['source']==checkpoint
   y[sl]=u['ids'];a[sl]=u['signed'];b[sl]=u['response']
  else:
   y[sl],a[sl],b[sl]=forecasts(fn,fp[sl],hist,ds,ids[sl])
   save(f,ids=y[sl],signed=a[sl],response=b[sl],source=np.array(checkpoint))
  if i%4096==0:stamp(k,i,round(time.time()-t,2))
 for x,h in zip(out,(y,a,b)):np.testing.assert_array_equal(x.astype(h.dtype),h[sample])
 np.testing.assert_array_equal(ids,y[:,:64]);assert np.isfinite(a).all()and np.isfinite(b).all()
 duplicate=(y[:,112:,None]==y[:,None,64:112]).any(2)
 mask=np.ones(y.shape,bool);mask[:,112:]=~duplicate
 f=auxpath(k);save(f,origin=base['origin'],ids=y,signed=a,response=b,cols=np.asarray(COLS),unique=mask)
 done(name,[f],program=source,summary=stats,cells=n,distinct=int(mask.sum()),duration=time.time()-t,
   smoke=2*160*len(COLS)*2,single=True,duplicate=True,shapes=[list(y.shape),list(a.shape)])
def main_aux():
 assert not LOCAL and SCOPE=='publication'
 p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true');p.add_argument('--slot',type=int,default=SLOT)
 args=p.parse_args();start=time.time();fn=compiled()
 if args.probe:
  for key in ('2010_01','2021_04','offaxis','supported_late'):one_aux(fn,key,True)
  f=F/'linked/aux_probe.json'
  write(f,dict(source=auxprov(),seconds=time.time()-start,compiled=True,checked=76800))
  done('linked_aux_probe',[f])
 else:one_aux(fn,BATCH[args.slot-1],False)
if __name__=='__main__':main_aux()
