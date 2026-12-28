"""Catalogue-specific chemical response transfer under crossed, nested cluster holds."""
from reference19 import *
import votes19 as v
from readvotes19 import centre,ridge,gradient
import ctypes as ct,subprocess,time,argparse
from threadpoolctl import threadpool_limits
H=int(os.getenv('THREADS','2'))
G=Z/'inputs/registry/full'
LABEL='catalogue01'
MAPPING='abf0a217b87725e782ce22afddefd7285c6f550bee1e28af00aad51279af9c1e'
def build():
 dest=Path(os.environ['TMPDIR'])/('catalogue'+str(os.getpid())+'.so')
 subprocess.run(['g++','-O3','-march=native','-fopenmp','-fPIC','-shared','-std=c++14',str(ROOT/'centre19.cpp'),'-o',str(dest)],check=True)
 lib=ct.CDLL(str(dest))
 lib.conditional.argtypes=[ct.c_int]*9+[ct.c_void_p]*12
 lib.conditional.restype=ct.c_int
 return lib
def gram(x):
 a=np.asarray(x,'f').reshape(len(x),-1);assert np.isfinite(a).all()
 u=a/np.linalg.norm(a,axis=1,keepdims=True).clip(1e-6)
 return u@u.T
def catalogue(tag,z):
 p=ROOT/'catalogue_rows.json';assert sha(p)==MAPPING
 pin=get(p);r=pin[tag]
 for k,d in pin['files'].items():assert sha(G/k)==d,k
 a=array(G/'axis.npz',['axis_sha256','length','seq_sha256'])
 assert str(a['axis_sha256'])==pin['axis']
 index=np.array(r['rows']);n=len(index);ok=index>=0;base=index.clip(0)
 assert r['prefix_sha256']==get(ROOT/'sets.json')[tag+'_receptor_sets.npz']['key']
 assert np.array_equal(np.unique(z['t']),np.arange(n))
 assert hashlib.sha256('\n'.join(str(a['seq_sha256'][i])if i>=0 else '' for i in index).encode('ascii')).hexdigest()==r['mapping_sha256']
 assert np.unique(index[ok]).size==ok.sum()==r['unique']
 def restricted(x):
  y=x[base].astype('f',copy=True);y[~ok]=0.;return y
 bio={};data=array(G/'embeddings.npz');assert str(data['axis_sha256'])==pin['axis']
 quality=restricted(data['quality'])
 assert quality.shape==(n,18,4)
 qual=np.column_stack((ok,np.log1p(a['length'][base]*ok),quality.reshape(n,-1))).astype('f')
 def compose(k,cols):
  bio[k]=np.mean([gram(restricted(data[c]))for c in cols.split()],axis=0)
 compose('domain','pfam interpro')
 compose('molecular','ontology_mf exp_mf')
 compose('pathway','reactome ontology_bp ontology_cc')
 compose('physical','complex physical biogrid_low string_experimental')
 compose('dated','before24_mf before24_bp before24_cc')
 for k,name in [('whole','esm'),('region','esm_domain'),('cavity','esm_cavity'),('placebo','esm_cavity_control')]:
  m=restricted(np.load(G/(name+'.npy'),mmap_mode='r'))
  bio[k]=np.mean([gram(m[:,t])for t in range(m.shape[1])],0)
 assert all(np.max(np.abs(x[~ok]),initial=0)<1e-6 for x in bio.values())
 print('registry',tag,n,ok.sum(),ok[z['t']].sum(),'mapped arrays',list(bio),flush=True)
 return bio,qual,ok
def describe(tag,z):
 bio,qual,ok=catalogue(tag,z)
 raw,seq=v.features(tag,v.setup())
 ligand=np.ascontiguousarray(np.stack([raw['fp'],raw['middle'],raw['graph']]),'f')
 rec={'sequence':.5*seq['esm']+.5*seq['protbert'],'align':seq['local'],**bio}
 receptor=np.ascontiguousarray(np.stack(list(rec.values())),'f')
 return ligand,receptor,list(rec),qual,ok
def signed(z,rows,ix,q,qual,ok,seed):
 for name in ('drug','t','dc','tc'):assert not np.intersect1d(z[name][ix],z[name][q]).size
 donor,inv,cnt=np.unique(z['t'][ix],return_counts=True,return_inverse=True)
 inv=inv.ravel();y=z['y'][ix]
 pos=np.bincount(inv,weights=y,minlength=len(donor))
 # Preserve missing-annotation status. Permute full donor identities, not individual rows.
 rng=np.random.default_rng(seed);assign=donor.copy()
 for present in [False,True]:
  take=np.flatnonzero(ok[donor]==present)
  if len(take)<2:continue
  rank=np.lexsort((rng.random(len(take)),np.round(qual[donor[take],1]),np.floor(np.log2(1+cnt[take])),np.floor(qual[donor[take],2::4].sum(1)/4.)))
  blocks=np.array_split(take[rank],max(1,len(take)//7))
  for group in blocks:assign[group]=donor[np.roll(group,rng.integers(1,len(group)))]
 np.testing.assert_array_equal(ok[donor],ok[assign]);assert np.array_equal(np.sort(assign),donor)
 tab=[z['drug'][q],z['t'][q],z['drug'][ix],inv,y,cnt,pos,donor,assign]
 return [np.ascontiguousarray(x,dtype='i4')for x in tab]
def transform(lib,z,r,q,seed,desc,check=False):
 a,b,names,qual,ok=desc
 u=signed(z,len(q),r,q,qual,ok,seed)
 qd,qt,rd,rt,y,cnt,pos,don,swap=u
 def calc(values):
  batch=len(values[0]);result=np.empty((batch,2,len(b),3+16*len(a)),dtype='f')
  args=[a,b,*values,result]
  assert all(v.flags.c_contiguous and v.dtype.itemsize==4 for v in args)
  assert not lib.conditional(H,a.shape[1],b.shape[1],len(r),batch,len(cnt),len(a),len(b),2,*[v.ctypes.data for v in args])
  return result
 out=calc(u)
 if check:
  np.testing.assert_array_equal(out[:1],calc([qd[:1],qt[:1],*u[2:]]))
  for arm,group in enumerate([don,swap]):
   for view in [0,3,len(b)-1]:
    def attention(x,v):
     x=x.astype(float);return np.exp(np.clip((x-x.mean())/max(1.e-4,x.std()),-5.,7.)*v)
    w=attention(b[view,qt[0],group],.935);row=out[0,arm,view]
    np.testing.assert_allclose(row[3],np.average((pos+.5)/(cnt+1),weights=w),atol=2e-6)
    for j in range(len(a)):
     h=attention(a[j,qd[0],rd],.79);yh=np.bincount(rt,weights=h*y)/np.bincount(rt,weights=h)
     r0=row[3+16*j:]
     np.testing.assert_allclose(r0[2],np.average(yh-pos/cnt,weights=w),atol=2e-6)
     np.testing.assert_allclose(r0[12],np.average(y,weights=w[rt]*h/cnt[rt]),atol=2e-6)
 return out
def prepare(raw,z,i,desc,lib,seed):
 key=str(i//4)+str(i%4);r=raw['r'+key];q=raw['i'+key];g=raw['episode'+key]
 assert np.array_equal(q,np.flatnonzero(z['fold']==i))
 assert np.array_equal(r,np.flatnonzero((z['fold']//4!=i//4)&(z['fold']%4!=i%4)))
 folds=g[:len(r)];assert np.array_equal(np.unique(folds),np.arange(9))and np.all(g[len(r):]==9)
 values=np.empty((len(g),2,len(desc[2]),3+16*len(desc[0])),'f')
 counted=np.zeros(len(g),'i4')
 for j in range(10):
  refs=r[(folds//3!=j//3)&(folds%3!=j%3)] if j<9 else r
  which=np.flatnonzero(g==j);test=r[which]if j<9 else q
  values[which]=transform(lib,z,refs,test,seed+i*31+j,desc,i==0 and j in (0,9))
  counted[which]+=1
 assert np.all(counted==1)
 return dict(rows=np.r_[r,q],episode=g,values=values,base=raw['x'+key],original=raw['names'],names=desc[2],metadata=desc[3][z['t'][np.r_[r,q]]])
def layout(inputs):
 vals=inputs['values'];base=inputs['base'];qual=inputs['metadata'];n=len(vals);names=list(inputs['names'])
 assert base.shape==(n,39)
 def block(keys,a=0):
  return vals[:,a,[names.index(k)for k in keys.split()]].reshape(n,-1)
 seq=block('sequence align')
 x=np.column_stack([base,seq,qual]);real='domain molecular pathway physical dated whole region cavity'
 yield 'historical',base
 yield 'sequence_response',np.column_stack([base,seq])
 yield 'availability',np.column_stack([base,qual])
 yield 'reference',x
 yield 'paired',np.column_stack([x,block(real)])
 yield 'reassigned',np.column_stack([x,block(real,1)])
 yield 'paired_only',block(real)
 for k in ['domain','molecular','pathway','physical','dated','whole','region','cavity','placebo']:
  yield 'add_'+k,np.column_stack([x,block(k)])
 yield 'biology',np.column_stack([x,block('domain molecular pathway physical dated')])
 yield 'structural',np.column_stack([x,block('whole region cavity')])
 yield 'placebo_region',np.column_stack([x,block('whole region placebo')])
def train(inputs,y,seed,check):
 state={};outputs={}
 for key,x in layout(inputs):
  scale,mu,sd=centre(x,len(y))
  rr,coef=ridge(scale,y);(lo,hi),trees=gradient(scale,y,seed)
  # Raw scores share response orientation. The reference and reassignment use the same weights.
  pred=.5*rr+.25*(lo+hi)
  outputs[key]=pred
  if key in ('paired','reassigned','reference','historical'):
   outputs[key+'_kernel']=rr;outputs[key+'_tree']=hi
  for tag,field in zip(('mu','sd','coef','trees'),(mu,sd,coef,trees)):state[key+'_'+tag]=field
  if check:
   ix=np.arange(0,len(hi),max(1,len(hi)//5))
   np.testing.assert_allclose(rr[ix],((x[len(y)+ix]-mu)/sd).clip(-5,5)@coef,atol=5e-6)
   import lightgbm as lg
   replica=lg.Booster(model_str=trees)
   np.testing.assert_allclose(replica.predict(scale[len(y)+ix],raw_score=True,num_threads=H),hi[ix],atol=1.e-7)
 outputs['expanded']=outputs['paired']-outputs['reference']
 outputs['dual']=outputs['paired']-outputs['reassigned']
 return outputs,state
def run(cfg):
 k=cfg.slot-1;tag=TAGS[k//6];seed=SEEDS[k%6];ident=tag+'_'+str(seed)
 z=pack(tag,seed);vfile=D/('nested_'+ident+'.npz');fp=sha(vfile)
 assert fp==get(ROOT/'nested_inputs.json')[vfile.name]['sha']
 folder=Path('crossed')/(LABEL+('_check'if cfg.pilot else ''))/ident
 sig={k:sha(ROOT/k)for k in ['centre19.py','centre19.cpp','reference19.py','kernel19.cpp','votes19.py','readvotes19.py','catalogue_rows.json','CATALOGUE_TEST.md']}
 start=time.time();lib=build()
 with threadpool_limits(limits=H,user_api='blas'),np.load(vfile)as raw:
  data=describe(tag,z)
  for i in range(1 if cfg.pilot else 16):
   f=X/'results'/folder/f'cell{i:02d}.npz';w=X/'models'/folder/f.name;rf=f.with_suffix('.json')
   if rf.exists():
    rec=get(rf);assert rec['signature']==sig and rec['sha']==sha(f)and rec['weights']==sha(w)
    continue
   v0=prepare(raw,z,i,data,lib,seed);print('field',tag,seed,i,round(time.time()-start,1),flush=True)
   r=v0['rows'][v0['episode']<9];q=v0['rows'][v0['episode']==9]
   pred,weights=train(v0,z['y'][r].astype(float),seed+37*i,i==0)
   mat=np.column_stack(list(pred.values()));assert mat.shape[0]==len(q)and np.isfinite(mat).all()
   save(w,**weights)
   save(f,indices=q,logits=mat,names=list(pred),primary=z['primary'][q],static=z['static'][q],mapped=data[-1][z['t'][q]],rows=v0['rows'],fold=v0['episode'])
   rec=dict(signature=sig,cell=i,tag=tag,seed=seed,sha=sha(f),weights=sha(w),job=os.getenv('PBS_JOBID'),release=os.getenv('REL'),
       source=fp,train=len(r),hold=len(q),seconds=round(time.time()-start,2))
   tmp=rf.with_suffix('.writing');tmp.write_text(json.dumps(rec,indent=1)+'\n');tmp.replace(rf)
   print('cell',tag,seed,i,len(r),len(q),rec['seconds'],flush=True)
if __name__=='__main__':
 arg=argparse.ArgumentParser();arg.add_argument('--slot',type=int,default=int(os.getenv('SLOT','1')));arg.add_argument('--pilot',action='store_true')
 run(arg.parse_args())
