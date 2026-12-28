"""Molecule-wise graph retrieval. Only historical references and fitted coefficients required."""
from pathlib import Path
import ctypes as ct
import gzip,hashlib,json,os,subprocess,shutil,tempfile,platform,threading
import numpy as np
import skeleton_kernel19 as k

KERNEL='a0e2ede0c0279478b9bbace3be8fd38cb192daaafcca00016aaea201d3a8bc72'
TRAIN='ae9b31797572d8890869af20ba9d53a204d082d126797849a43005019169ca01'
CODE=Path(__file__).resolve().parent
ARMS=('anonymous','typed','exclude_anonymous')
T,S=2637,2117
CHUNK=128

def check(expr,reason):
    if not expr:raise ValueError(reason)
def checksum(path):
    with open(path,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verified(path,key):
    path=Path(path).resolve()
    check(checksum(path)==key,'Content mismatch for '+path.name)
    return path
def read(path):
    with np.load(path,allow_pickle=False)as f:return {v:f[v]for v in f.files}

def compile_functions(temp,sources):
    names=[('tree_retrieve',4,11),('skeleton_seek',5,13),('tree_match',3,6)]
    result={}
    cc=shutil.which('g++')
    if not cc and os.name=='nt':cc=r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
    check(cc and Path(cc).is_file(),'g++ required for native kernels')
    folder=Path(tempfile.mkdtemp(dir=temp,prefix='skel_'))
    flags=['-O3','-ffp-contract=off','-std=c++17','-fopenmp','-shared']
    flags+=['-static']if os.name=='nt'else['-fPIC']
    if platform.machine().lower()in ('x86_64','amd64')and (os.name=='nt'or 'popcnt'in Path('/proc/cpuinfo').read_text().lower()):
        flags.append('-mpopcnt')
    for symbol,ints,pointers in names:
        name=symbol+'19.cpp'
        file=verified(CODE/name,sources[name])
        lib=folder/(symbol+('.dll'if os.name=='nt'else'.so'))
        env=dict(os.environ,TMPDIR=str(folder),TMP=str(folder),TEMP=str(folder),
            PATH=str(Path(cc).parent)+os.pathsep+os.environ['PATH'])
        subprocess.run([cc,*flags,str(file),'-o',str(lib)],env=env,check=True)
        method=getattr(ct.CDLL(str(lib)),symbol)
        method.restype=ct.c_int
        method.argtypes=[ct.c_int]*ints+[ct.c_void_p]*pointers
        result[symbol]=method
    return result

def starts(dims):
    out=np.zeros((len(dims)+1,3),'i4')
    full=np.cumsum(dims,axis=0,dtype='i8')
    check(full.max()<=np.iinfo(np.int32).max,'Query graph exceeds native indices')
    out[1:]=full
    return out

def mixed_forest(query,donors,addresses):
    base=donors['starts']
    widths=base[addresses+1]-base[addresses]
    table=starts(np.concatenate((np.diff(query['starts'],axis=0),widths)))
    parts={'starts':table,'mass':np.concatenate((query['mass'],donors['mass'][addresses]))}
    for j,name in enumerate(('nodes','edges','port')):
        length=widths[:,j]
        skip=np.cumsum(length)-length
        mapping=np.repeat(base[addresses,j]-skip,length)+np.arange(length.sum())
        parts[name]=np.concatenate((query[name],donors[name][mapping]))
    return parts

def forest(raw,vocabulary):
    names,nodes,arcs,ports,dims,loss=raw
    check(not loss and (dims[:,0]>0).all(),'Incomplete query graph')
    # Non-dictionary tokens have no matches. Their assigned addresses can
    # vary but none can equal a historical code.
    codes=np.array([vocabulary.get(key,len(vocabulary)+idx)for idx,key in enumerate(names)],'i4')
    nodes[:,1:3]=codes[nodes[:,1:3]]
    start=starts(dims)
    mass=np.add.reduceat(nodes[:,0],start[:-1,0]).astype('i4')
    return dict(starts=start,nodes=nodes,edges=arcs,port=ports,mass=mass)

def raw_columns(fields,basis,weights,arms,held_fold):
    output={}
    for arm in arms:
        matrix=fields.get(arm)
        rows=[held_fold]if held_fold is not None else list(range(4))
        layer=[]
        for j in rows:
            a='f'+str(j)+'__active__'+arm
            # Fixed per-row arithmetic for an input-only prediction. The
            # original large-matrix calibration used a BLAS product in f32.
            prediction=np.einsum('ij,j->i',matrix,weights[a+'_raw'],dtype='d',optimize=False)
            known=np.einsum('ij,j->i',basis,weights[a+'_known'],dtype='d',optimize=False)
            layer.append(prediction-known)
        values=np.stack(layer).mean(0).astype('f')
        check(np.isfinite(values).all(),'Invalid graph correction')
        output[arm]=values
    return output

class GraphOrder:
    def __init__(self,model_path,manifest,expected,service,temp,threads):
        verified(k.__file__,KERNEL)
        check(isinstance(threads,int)and threads>=1,'Invalid worker count')
        record=json.loads(verified(manifest,expected).read_text())
        check(record['trained']==TRAIN and not record['held_outcomes']and not record['compounds_in_query_bank'],'Unapproved training identity')
        check(tuple(record['arms'])==ARMS and record['rdkit']==k.rdBase.rdkitVersion,'Runtime or model mismatch')
        home=Path(model_path)
        def file(name):return verified(home/name,record['files'][name])
        self.threads=threads
        self.functions=compile_functions(temp,record['compiler_source'])
        self.service=service
        self.lock=threading.Lock()
        self.weights=read(file('calibration.npz'))
        self.graph=read(file('forests.npz'))
        registry=json.loads(gzip.decompress(file('registry.json.gz').read_bytes()))
        self.vocabulary={v:i for i,v in enumerate(registry['rings'])}
        self.shapes={v:i for i,v in enumerate(registry['shapes'])}
        del registry
        self.data=read(file('roles.npz'))
        e=self.data['eligible']
        check(len(e)==S and np.array_equal(e,np.flatnonzero(service.model.codes[:-1]>=0)),'Unsupported protein axis')
        np.testing.assert_array_equal(service.model.codes[e],np.arange(S))
        self.n=int(record['history'])
        self.data['bank']=np.arange(self.n,dtype='i4')
        self.fp=np.load(file('fingerprints.npy'),mmap_mode='r',allow_pickle=False)
        check(self.fp.shape==(self.n,5,256) and self.fp.dtype==np.uint8,'Invalid chemical matrix')
        self.mass=k.pop(self.fp[:,None])[:,0]
        source=read(file('support.npz'))
        source['channels']=np.load(file('topology.npy'),mmap_mode='r',allow_pickle=False)
        self.buffers={}
        for name,v in source.items():
            check(len(v)==self.n,'Incorrect support size')
            buf=np.empty((CHUNK+self.n,*v.shape[1:]),v.dtype)
            buf[CHUNK:]=v
            self.buffers[name]=buf

    def ordinary(self,packed,x):
        n=len(x['target'])
        index=np.empty((n,2,2),'i4')
        values=np.empty_like(index,dtype='u2')
        params=[self.fp,self.mass,x['ptr'],x['who'],x['alias'],packed,k.pop(packed[:,None])[:,0],
                x['start'],x['target'],index,values]
        ok=self.functions['tree_retrieve'](self.n,len(packed),S,self.threads,
               *k.pointers(params,'u1 i2 i4 i4 i4 u1 i2 i4 i2 i4 u2'))
        check(ok==0 and (index>=-1).all()and index.max()<self.n and not values[index<0].any(),'Ordinary search failed')
        return values

    def topology(self,strings,packed,x):
        n=len(strings)
        check(1<=n<=CHUNK,'Unexpected graph batch')
        raw,vectors,keys=k.parse([(line,fp[0].tobytes())for line,fp in zip(strings,packed)])
        query=forest(raw,self.vocabulary)
        # Canonical strings determine equality. Every unseen identity lies
        # outside the registered bank regardless of other submitted molecules.
        labels=np.array([self.shapes.get(z,-1)for z in keys],'i4')
        with self.lock:
            numbers={v:t[CHUNK-n:]for v,t in self.buffers.items()}
            numbers['channels'][:n]=vectors
            numbers['shape_id'][:n]=labels
            numbers['counts'][:n]=k.pop(vectors)
            try:
                matched=k.process(self.functions['skeleton_seek'],x,numbers,numbers['counts'],self.threads)
            finally:
                for z in numbers.values():z[:n]=0
        return matched,query

    def evidence(self,strings,packed,native):
        n=len(strings)
        check(1<=n<=CHUNK and len(native)==n and len(packed)==n,'Input rows do not align')
        check(packed.shape==(n,5,256)and packed.dtype==np.uint8,'Five packed views required')
        check(native.shape==(n,72)and native.dtype.kind=='i'and native.min()>=-1 and native.max()<T,'Invalid native target IDs')
        good=native>=0
        check(good.sum(1).min()>=10,'Insufficient native nominees')
        canonical=self.service.model.codes[native]
        check((canonical[good]>=0).all(),'Unknown target')
        order=np.argsort(np.where(good,canonical,S),axis=1,kind='stable')
        i,j=np.nonzero(np.take_along_axis(good,order,axis=1))
        col=order[i,j]
        target=canonical[i,col].astype('i2')
        check((np.diff(i.astype('i8')*S+target)>0).all(),'Duplicate target')
        offset=np.r_[0,good.sum(1).cumsum()].astype('i4')
        x=dict(**self.data,start=offset,target=target,query=np.arange(n))
        packed=np.require(packed,dtype='u1',requirements=['C','A'])
        if packed.ctypes.data%8:packed=packed.copy(order='C')
        nearest=self.ordinary(packed,x)
        pairs,query=self.topology(strings,packed,x)
        donors=pairs['donor']
        active=donors>=0
        key=(i.astype('i8')[:,None,None,None]*self.n+donors)[active]
        table=np.zeros((1,8),'i2');reverse=np.zeros_like(donors)
        if len(key):
            history,inverse=np.unique(key,return_inverse=True)
            r,d=divmod(history,self.n)
            used,addr=np.unique(d,return_inverse=True)
            batch=mixed_forest(query,self.graph,used)
            combinations=np.column_stack((r,n+addr.ravel())).astype('i4')
            hits=k.align(self.functions['tree_match'],batch,combinations,self.threads)
            mass=batch['mass'][combinations]
            check(mass.min()>0 and mass.max()<32768,'Unrepresentable molecular size')
            table=np.concatenate((np.column_stack((mass.astype('i2'),hits)),table))
            reverse[:]=len(table)-1
            reverse[active]=inverse.ravel()
        return k.Fields(nearest,pairs['exact'],pairs['affinity'],reverse,table),i,col

    def contributions(self,strings,packed,native,known,held_fold=None,arms=ARMS):
        check(known.shape==(*native.shape,140)and np.isfinite(known).all(),'Incomplete native basis')
        check(held_fold is None or held_fold in range(4),'Unknown held role')
        check(not set(arms)-set(ARMS),'Unrecognized topology')
        fields,i,j=self.evidence(strings,np.ascontiguousarray(packed),native)
        basis=np.column_stack((known[i,j],fields.get('ordinary')))
        output=raw_columns(fields,basis,self.weights,arms,held_fold)
        result={}
        for name,values in output.items():
            z=np.zeros_like(native,'f');z[i,j]=values;result[name]=z
        return result
    def forecast(self,strings,packed,native,features,names,held_fold=None,arms=ARMS):
        from compact_service19 import arrays
        svc=self.service
        a=svc.model.molecular(packed,native)
        b=svc.activations(packed,native)
        x,m,perm=arrays(native,features,list(names),a,svc.columns,svc.votes)
        _,z,verify=arrays(native,features,list(names),b,svc.columns,svc.votes)
        np.testing.assert_array_equal(perm,verify)
        known=np.concatenate((x,m,z),axis=-1)
        restore=np.take_along_axis(known,np.argsort(perm,1)[:,:,None],axis=1)
        return self.contributions(strings,packed,native,restore,held_fold,arms)

