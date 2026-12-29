"""Forward 2012–2023 analog retrieval plus the submitted later molecules.

Three scales per view preserve both local evidence from very close ligands
and a second, capped neighbourhood for transfer to new chemistry. The
symmetric searches use Tanimoto. The third favours a query substituent
extension relative to a previously tested smaller core.
"""
from prospect_input22 import *
import argparse
POLICY=dict(local=72,remote=36,core=36)
MAX=.58
def spec():
    return {v:sha(Path(__file__).with_name(v))for v in ('prospect_input22.py','prospect_search22.py',
           'tetrad_data22.py','themes22.py','thematic22.py','condense22.py')}
def search(a,b,cases,batch,threshold):
    # Counts and intersections are exact for 2048-bit vectors in fp16.
    ref=b.sum(1)
    tables={k:[]for k in cases}
    for start in range(0,len(a),batch):
        block=a[start:start+batch]
        matched=block@b.T
        size=block.sum(1,keepdim=True)
        sim=matched/(ref[None]-matched+size).clamp_min_(1.)
        def emit(name,value):
            s,i=torch.topk(value,cases[name],dim=1,largest=True,sorted=True)
            tables[name].append((i.int().cpu().numpy(),s.cpu().numpy()))
        if 'local'in cases:emit('local',sim)
        if 'remote'in cases:
            # Use an explicit half comparison. No receiver-dependent
            # hard negative or test-side label enters the selector.
            sim.masked_fill_(sim>threshold,-1.)
            emit('remote',sim)
        del sim
        if 'core'in cases:
            z=matched/(.27*size+.73*ref[None]).clamp_min_(.01)
            emit('core',z.clamp_(0.,1.))
            del z
        del matched
    return {name:tuple(np.concatenate(terms)for terms in zip(*pairs))for name,pairs in tables.items()}
def verify(v,table,q,r,key,rng):
    n=min(64,len(q))
    indexes=rng.choice(len(q),size=n,replace=False)
    i,s=table[key];selected=i[indexes]
    assert i.min()>=0 and i.max()<len(r)and s.min()>=0. and s.max()<=1.
    assert np.all(np.diff(s,axis=1)<=0.)and np.all(np.diff(np.sort(i,axis=1),axis=1)>0)
    left=np.unpackbits(v[q[indexes]],axis=1)[:,None,:]
    right=np.unpackbits(v[r[selected]],axis=2)
    intersection=np.sum(left&right,axis=2)
    if key=='core':
        expected=intersection/(.27*left.sum(2)+.73*right.sum(2)).clip(min=.01)
        tolerance=.002
    else:
        expected=intersection/np.maximum(1,(left|right).sum(2))
        tolerance=.0003
        if key=='remote':assert s.max()<=np.float16(MAX)
    diff=np.abs(expected-s[indexes])
    if diff.max()>tolerance:raise ValueError((key,float(diff.max())))
    return dict(requests=n,checks=expected.size,peak=float(diff.max()),exact=int((s[:,0]==1.).sum()),
        average=float(s[:,0].astype('f').mean()))
def get_bank(p,index):
    dst=torch.empty((len(index),2048),device=p.device,dtype=torch.float16)
    for j in range(0,len(index),8192):
        rows=torch.as_tensor(index[j:j+8192],device=p.device,dtype=torch.long)
        dst[j:j+len(rows)]=unpack(p.index_select(0,rows))
    return dst
def run(d,frame,output,cache,width,seed,views,device):
    year=frame.year
    clock=time.time()
    source=output/f'{year}.json';artifact=cache/f'{year}.npz'
    recipe=dict(script=spec(),controls=frame.control,protocol=d.pin,width=width,seed=seed,
              views=views,proposals=POLICY,threshold=MAX)
    if source.exists()and artifact.exists():
        m=json.loads(source.read_bytes())
        assert m['protocol']==recipe
        if sha(artifact)==m['file']:return sha(source)
        raise ValueError('Unexpected scratch file')
    rng=np.random.default_rng(seed+year)
    refs=frame.donors[rng.permutation(len(frame.donors))]
    indices=frame.index
    fields={};tests=[]
    for view in views:
        x=d.fp[:,view].copy();bits=torch.as_tensor(x,device=device,dtype=torch.uint8)
        b=get_bank(bits,refs);a=get_bank(bits,indices)
        y=search(a,b,POLICY,width,MAX)
        tests.append({name:verify(x,y,indices,refs,name,rng)for name in y})
        key='v'+str(view)+'_'
        for name,(sel,s)in y.items():
            fields[key+name]=refs[sel]
            fields[key+name+'_score']=s
        log('search',year,view,len(indices),len(refs),round(time.time()-clock,2))
        del x,bits,b,a,y
    atomic(artifact,lambda f:np.savez(f,index=indices,**fields))
    record(source,dict(protocol=recipe,file=sha(artifact),checks=tests,torch=str(torch.__version__),
           seconds=time.time()-clock,bytes=artifact.stat().st_size,hardware=torch.cuda.get_device_name(),
           fields={k:digest(x)for k,x in fields.items()}))
    log('neighbours',year,sha(source),artifact.stat().st_size)
    return sha(source)
def go():
    arg=argparse.ArgumentParser();arg.add_argument('--years',nargs='+',type=int,default=list(range(FUTURE,START-1,-1)))
    a=arg.parse_args()
    assert all(START<=x<=FUTURE for x in a.years)
    base,cache=folder(os.environ['UNIT'])
    for p in (base,cache):p.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    d=registered()
    results={};t=time.time()
    for yr in a.years:
        f=frame(d,yr)
        results[str(yr)]=run(d,f,base,cache,384,930611,list(range(5)),'cuda')
    record(base/'complete.json',dict(script=spec(),files=results,inputs=d.pin,time=time.time()-t,
             peak=torch.cuda.max_memory_allocated(),job=os.environ['PBS_JOBID'],release=os.environ['REL']))
if __name__=='__main__':go()
