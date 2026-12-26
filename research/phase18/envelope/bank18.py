"""Rebuild a bounded, exact development-only neighbour packet from Phase XVI."""
from paths18 import *
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=R/'envelope'
CORE=R.parent/'phase16_2026-12-20/core'
PHYS=CORE/'evidence'
HIST=R/'fixed/earlier/prior_earlier.npz'
ARR=R/'fixed/bank_dev.npz'
CODE=BASE.parent/'phase16_2026-12-20/core/supports16.py'
EARLY='474a5fb1ad5b0ca79a43e068ec5a3aaeb94d4f709a4158d62caa3490e5e52c2c'
DEV='836f047c7e3cf0d5dbbe71568733d9bc41b43995e60e1b57c8c04c7ebf92ae3f'
DEV16='eae3c22178bf4ad324d2817388555913554e390310b91d6059f9ca73e7db758b'
BANKS=(CORE/'molecular/packed.npy',PHYS/'broadfp.npy')
COUNT,WIDTH,OFFSET,SHIFT,TT=3532,46,18324,658360,2637
PICK=5
def stampfile(k):return ROOT/(k+'.json')
def archive(k,files,**meta):
 proof=stampfile(k)
 assert not proof.exists()
 write(proof,dict(files={p.relative_to(ROOT).as_posix():sha(p)for p in files},utc=time.strftime('%FT%TZ',time.gmtime()),**meta))
 stamp('confirmed',k,len(files))
def bind(k):
 desc=load(stampfile(k))
 for s,f in desc['files'].items():assert sha(ROOT/s)==f,s
 return desc
def compressed(f,**kw):
 t=tmp(f)
 with t.open('wb')as h:np.savez_compressed(h,**kw)
 t.replace(f)
def bank():
 assert sha(HIST)==EARLY
 z=read(HIST,'native','clean','groups','fold','access','cluster','similarity','fp','activation','ranking','boost')
 ids=z['native']
 assert ids.shape==(COUNT,WIDTH)and ids.min()>=0 and ids.max()<TT and z['clean'].sum()==3518
 assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
 for key in ('cluster','groups'):
  i=z[key][z['clean']];f=z['fold'][z['clean']]
  assert len(np.unique(i))==len(np.unique(np.column_stack([i,f]),axis=0))
 return z
def setup():
 if stampfile('bank').exists():bind('bank');return
 assert LOCAL and SCOPE=='publication'
 z=bank();ids=z['native'].ravel()
 inputs=[CORE/'devpanel.npz',PHYS/'index.npz',*BANKS];parts=[]
 refs=np.full((len(ids),7,PICK),-1,'i4')
 scores=np.zeros_like(refs,'f')
 total=np.zeros((len(ids),7),'u1')
 used=np.zeros(len(ids),'i4')
 witness=read(inputs[1],'pointer','ids','early')
 ptr,mem,early=[witness[k]for k in ('pointer','ids','early')]
 assert ptr[-1]==len(mem)==3188201 and len(early)==1401655
 assert early[:SHIFT].all()
 assert sha(inputs[0])==DEV16
 old=read(inputs[0],'ids','fold')
 assert np.array_equal(old['ids'][OFFSET:],z['native']) and np.array_equal(old['fold'][OFFSET:],z['fold'])
 for j in range(64):
  p=PHYS/'dev'/('v%03d.npz'%j);parts.append(p)
  a=read(p);mask=a['coord']>=OFFSET*WIDTH
  ix=a['coord'][mask]-OFFSET*WIDTH;used[ix]+=1
  assert len(np.unique(ix))==len(ix)
  r,s=a['ref'][mask],a['similarity'][mask]
  assert r.shape==s.shape==(len(ix),7,10)
  assert np.all(np.diff(s,axis=2)<=1.e-6)and np.isfinite(s).all()
  assert (s[r<0]==0).all()and r.min(initial=-1)>=-1 and r.max(initial=0)<len(early)
  assert early[r[r>=0]].all()
  # Check every returned historical compound against its target and role.
  slots=ids[ix]*7
  for t in np.unique(slots):
   which=slots==t
   for role in range(7):
    f=r[which,role].ravel();f=f[f>=0]
    i=t+role;ok=mem[ptr[i]:ptr[i+1]]
    if len(f):
     assert len(ok)>0 and np.isin(f,ok).all()
  refs[ix]=r[:,:,:PICK];scores[ix]=s[:,:,:PICK];total[ix]=(r>=0).sum(2)
 assert (used==1).all()
 fp=[np.load(p,mmap_mode='r')for p in BANKS]
 assert [f.shape for f in fp]==[(658360,5,256),(743295,5,256)]
 assert all(f.dtype==np.uint8 for f in fp)
 hashes={p.relative_to(CORE).as_posix():sha(p)for p in inputs+parts}
 out=ROOT/'neighbours.npz';compressed(out,refs=refs,scores=scores,count=total)
 f=read(out)
 for k,v in [('refs',refs),('scores',scores),('count',total)]:assert np.array_equal(v,f[k])
 archive('bank',[out],version=1,code=sha(Path(__file__)),plan=sha(HERE/'PLAN.md'),routine=sha(CODE),
         historical=hashes,registered=EARLY,queries=COUNT,positions=len(ids),roles=7,references_per_role=PICK,
         donors_used=int((refs>=0).sum()),distinct=int(np.unique(refs[refs>=0]).size),checked=int(total.sum()))
if __name__=='__main__':setup()
