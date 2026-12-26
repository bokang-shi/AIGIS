"""Exact scan over supplementary human journal observations, CPU PBS."""
from linked_bank18 import *
import argparse,ctypes as ct,subprocess,tempfile
HERE=Path(__file__).resolve().parent
ENGINE=HERE/'linked_scan18.cpp'
COLS='count positives weak exact_fraction binding_fraction nearest morgan view blend positive negative report active_average weak_average contrast mean deviation centered evidence effective active_rate weak_rate signed_fraction conditional_active local_exact local_binding recent burden ic50 present'.split()
assert len(COLS)==30
EDGES=['q','t','sign','ep','exact','binding','age']
def compiled():
 f=Path(os.environ['TMPDIR'])/'linked_scan.so'
 args=['g++','-O3','-std=c++17','-fopenmp','-march=native','-fPIC','-shared',str(ENGINE),'-o',str(f)]
 subprocess.run(args,check=True)
 L=ct.CDLL(str(f));lib=L.linked_search
 lib.argtypes=[ct.c_int]*5+[ct.c_void_p]*7;lib.restype=ct.c_int
 return lib
def search(fn,fp,history,data,roster):
 n=len(fp);ids=np.empty((n,48),'i4');score=np.empty((n,112,len(COLS)),'f')
 edge=np.ascontiguousarray(np.column_stack([data[k]for k in EDGES]),dtype='i4')
 rec=np.ascontiguousarray(data['rec'],dtype='i4')
 roster=np.ascontiguousarray(roster,dtype='i4')
 assert fp.shape==(n,5,256)and history.shape==(len(data['lig']),5,256)
 assert fp.dtype==history.dtype==np.uint8 and fp.flags.c_contiguous and history.flags.c_contiguous
 assert edge.shape==(len(data['t']),7)and roster.shape==(n,64)
 rc=fn(TH,n,len(history),len(edge),len(rec),*[x.ctypes.data for x in (fp,history,edge,rec,roster,ids,score)])
 assert rc==0,rc
 u=np.column_stack((roster,ids))
 assert np.isfinite(score).all()and np.all((u>=0)&(u<20429))and (np.diff(np.sort(u,axis=1),axis=1)>0).all()
 return u,score
def reference_check(fp,bank,d,ids,x):
 # Independent implementation for all supplied positions including
 # unobserved targets, sign contrasts and non-binding associations.
 count=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1)
 active=np.asarray(d['sign'])==1;weak=d['sign']==0;r=d['rec'][d['t']]
 for i in range(len(fp)):
  v=[]
  for j in range(5):
   a=fp[i,j];b=bank[:,j]
   y=count[b&a].sum(1)/count[b|a].sum(1).clip(1)
   v.append(y)
  av=np.mean(v,0)[d['q']];h=np.max(v,0)[d['q']];c=v[0][d['q']]
  s=.57*av+.28*c+.15*h
  denom=np.sqrt(np.bincount(d['q'])[d['q']]);mass=np.exp(28.*(s-.53))/denom
  for t,value in zip(ids[i],x[i]):
   row=r==t
   if not row.any():assert np.all(value==0.);continue
   a=row&active;w=row&weak;m=mass[row].sum()
   expected=[np.log1p(row.sum()),np.log1p(a.sum()),np.log1p(w.sum()),d['exact'][row].mean(),d['binding'][row].mean(),
     av[row].max(),c[row].max(),h[row].max(),s[row].max(),s[a].max(initial=0),s[w].max(initial=0),
     s[row&~active&~weak].max(initial=0),av[a].max(initial=0),av[w].max(initial=0),s[a].max(initial=0)-s[w].max(initial=0),
     s[row].mean(),s[row].std(),(s[row].max()-s[row].mean())/(.053+s[row].std()),np.log1p(m),np.log1p(m*m/(mass[row]**2).sum()),
     mass[a].sum()/m,mass[w].sum()/m,(mass[a].sum()+mass[w].sum())/m,
     (mass[a].sum()+.00008)/(mass[a].sum()+mass[w].sum()+.00016),
     mass[row]@d['exact'][row]/m,mass[row]@d['binding'][row]/m,
     mass[row]@(1/(1.+.14*d['age'][row]))/m,(mass[row]@np.log(denom[row]**2))/m,
     mass[row]@(d['ep'][row]==2)/m,1.]
   np.testing.assert_allclose(value,expected,atol=.00054,rtol=.00035)
def path(key):return O/'linked'/('donor_'+key+'.npz')
def provenance():
 return {n:sha(HERE/n)for n in ['linked_bank18.py','linked_sources18.json','linked_scan18.cpp','linked_search18.py','LINKED_PROTOCOL.md']}
def one(fn,k,probe):
 name='linked_scan_'+k
 if not probe and (J/(name+'.json')).exists():assert verified(name)['program']==provenance();return
 t=time.time();fp,keys,doc,year,base=snapshots(k)
 d,stats=restrict(keys,doc,year)
 ref=np.ascontiguousarray(load_references(d))
 fp=np.ascontiguousarray(fp)
 ids=base['ids']
 sample=np.array([0,2,len(fp)-1,7,2,19])
 order,h=search(fn,fp[sample],ref,d,ids[sample])
 reference_check(fp[sample[:2]],ref,d,order[:2],h[:2])
 j,b=search(fn,fp[:1],ref,d,ids[:1])
 np.testing.assert_array_equal(j[0],order[0]);np.testing.assert_array_equal(b[0],h[0])
 for arr in (order,h):np.testing.assert_array_equal(arr[1],arr[4])
 stamp('verified',k,len(fp),stats,round(time.time()-t,2))
 if probe:
  s=time.time();search(fn,fp[:512],ref,d,ids[:512])
  stamp('pilot',k,512,round(time.time()-s,3));return
 root=SCR/'linked'/sha(ENGINE)[:16]/k
 n=len(fp);y=np.empty((n,112),dtype='i2');z=np.empty((n,112,len(COLS)),dtype='f2')
 checkpoint=hashlib.sha256(json.dumps(provenance(),sort_keys=True).encode()).hexdigest()
 for i in range(0,n,2048):
  sl=slice(i,i+2048);f=root/f'{i}.npz'
  if f.is_file():
   u=read(f);assert u['source']==checkpoint
   y[sl]=u['ids'];z[sl]=u['data']
  else:
   a,x=search(fn,fp[sl],ref,d,ids[sl]);y[sl]=a;z[sl]=x
   save(f,ids=y[sl],data=z[sl],source=np.array(checkpoint))
  if i%8192==0:stamp(k,i,round(time.time()-t,2))
 np.testing.assert_array_equal(order,y[sample]);np.testing.assert_array_equal(h.astype('f2'),z[sample])
 np.testing.assert_array_equal(ids,y[:,:64])
 assert np.isfinite(z).all()
 f=path(k);save(f,origin=base['origin'],ids=y,features=z,cols=np.asarray(COLS),rec=d['rec'])
 done(name,[f],program=provenance(),summary=stats,cells=len(fp),duration=time.time()-t,
  smoke=2*112*len(COLS),single=True,duplicate=True,shapes=[list(y.shape),list(z.shape)])
def main():
 assert not LOCAL and SCOPE=='publication'
 p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true');p.add_argument('--slot',type=int,default=SLOT)
 a=p.parse_args();t=time.time();fn=compiled()
 if a.probe:
  for k in ('2010_01','2021_04','offaxis','supported_late'):one(fn,k,True)
  f=F/'linked/pilot.json'
  write(f,dict(source=provenance(),seconds=time.time()-t,compiled=True,checked=26880))
  done('linked_pilot',[f])
 else:one(fn,BATCH[a.slot-1],False)
if __name__=='__main__':main()
