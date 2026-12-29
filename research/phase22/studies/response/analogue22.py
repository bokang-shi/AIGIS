"""One verified ledger of exact ligand-kernel intersections for the D bank."""
from pathlib import Path
import os,sys,json,time,subprocess,ctypes
import numpy as np
from slice22 import ROOT,HERE,BASE,sha
HISTORY='a550c661a4db17d83e3b6e84236f3f60c4d25a36efacf1deaa2c5f36f0fdca66'
INPUT='f03ac6d9fc42587dfefabd39c2fe3d84e94cf46e1e3ac41f9fe8739699647abc'
OUT=ROOT/'results/response'
SCR=Path(os.environ['SCR'])/'response'
PLAN=HERE/'ANALOGUE.md'
SOURCE=HERE/'analogue22.cpp'
Q=573;T=2607
THREADS=int(os.environ['THREADS'])
def log(*items):print(time.strftime('%FT%TZ',time.gmtime()),*items,flush=True)
def note(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    q=path.with_suffix('.part')
    q.write_text(json.dumps(data,indent=1,sort_keys=True,allow_nan=False)+'\n')
    q.replace(path)
    return sha(path)
def bank(key='amountA'):
    p=OUT/key/'verified.json'
    info=json.loads(p.read_bytes())
    assert info['source']==HISTORY and info['amounts']==INPUT and not info['held_labels']
    assert info['train_molecules']==328029 and info['test_molecules']==Q and info['targets']==T
    assert info['concentration']==639648 and info['titration']==59933 and info['additional']==50499
    def raw(n):
        src=SCR/key/(n+'.npy')
        assert sha(src)==info['arrays'][n]
        return np.load(src,allow_pickle=False)
    return info['train_molecules'],sha(p),raw
def run(unit):
    start=time.monotonic()
    n,src,raw=bank()
    d=SCR/unit;d.mkdir(exist_ok=True,parents=True)
    marker=OUT/unit/'verified.json'
    cfg=dict(code=sha(Path(__file__)),cpp=sha(SOURCE),source=src,plan=sha(PLAN),held_labels=0)
    if marker.exists():
        lock=json.loads(marker.read_bytes());assert lock['config']==cfg
        assert all(sha(d/k)==v for k,v in lock['files'].items());return
    x=raw('x')
    assert x.shape==(n+Q,5,256)and x.dtype==np.uint8 and x.flags.c_contiguous
    bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1,dtype='u1')
    area=bits[x].sum(axis=2,dtype='u2')
    assert (area[:,0]>0).all()
    lib=Path(os.environ['TMPDIR'])/'intersection.so'
    subprocess.run(['g++','-std=c++17','-fopenmp','-march=native','-fPIC','-shared','-O3',
                    str(SOURCE),'-o',str(lib)],check=True)
    fn=ctypes.CDLL(str(lib)).intersection
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
    fn.restype=None
    buffer=np.empty((Q,n,5),'u2')
    fn(n,Q,x.ctypes.data,buffer.ctypes.data)
    log('INTERSECTION',buffer.shape,round(time.monotonic()-start,2))
    for i in range(0,Q,97):
        z=bits[(x[:n]&x[i+n])].sum(axis=2,dtype='u2')
        np.testing.assert_array_equal(z,buffer[i])
    assert (buffer<=area[n:,None,:]).all() and (buffer<=area[None,:n,:]).all()
    outputs={}
    for file,v in [('count.npy',buffer),('size.npy',area)]:
        p=d/file
        with p.open('wb')as f:np.save(f,v,allow_pickle=False)
        outputs[file]=sha(p)
    stamp=note(marker,dict(config=cfg,files=outputs,seconds=time.monotonic()-start,
                          comparisons=n*Q,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('SEALED',stamp)
if __name__=='__main__':run(sys.argv[1])
