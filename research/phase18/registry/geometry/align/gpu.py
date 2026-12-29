"""Compile and launch the shipped local alignment kernel via PyTorch's CUDA runtime.

This needs the existing CUDA-enabled PyTorch binary and NVIDIA driver. No
compiler installation, persistent compiler products or network access.
"""
import ctypes as C
from pathlib import Path
import os,sys
import torch,numpy as np
HERE=Path(__file__).resolve().parent
KERNEL=HERE/'local.cu'
def check(code,stage):
 if code!=0:raise RuntimeError(f'CUDA error {code} in {stage}')
def _libs():
 if os.name=='nt':
  folder=Path(torch.__file__).parent/'lib'
  nvrtc=next(p for p in sorted(folder.glob('nvrtc64_*.dll'))if '.alt.'not in p.name)
  driver=Path(os.environ['SystemRoot'])/'System32'/'nvcuda.dll'
  return C.WinDLL(str(nvrtc)),C.WinDLL(str(driver))
 nvrtc=Path(torch.__file__).parents[1]/'nvidia'/'cuda_nvrtc'/'lib'/'libnvrtc.so.12'
 return C.CDLL(str(nvrtc if nvrtc.exists()else 'libnvrtc.so.12')),C.CDLL('libcuda.so.1')
def compile_local(nv,arch,width):
 source=KERNEL.read_bytes();program=C.c_void_p()
 check(nv.nvrtcCreateProgram(C.byref(program),source,b'local.cu',0,None,None),'create program')
 flags=[f'--gpu-architecture=compute_{arch}'.encode(),b'--std=c++14',f'-DWIDTH={width}'.encode()]
 options=(C.c_char_p*len(flags))(*flags)
 result=nv.nvrtcCompileProgram(program,len(flags),options)
 n=C.c_size_t();check(nv.nvrtcGetProgramLogSize(program,C.byref(n)),'log size')
 if n.value>1:
  log=C.create_string_buffer(n.value);check(nv.nvrtcGetProgramLog(program,log),'log')
  print(log.value.decode(),flush=True)
 check(result,'compile')
 check(nv.nvrtcGetPTXSize(program,C.byref(n)),'PTX size')
 out=C.create_string_buffer(n.value)
 check(nv.nvrtcGetPTX(program,out),'get PTX');check(nv.nvrtcDestroyProgram(C.byref(program)),'destroy')
 return out
class Engine:
 def __init__(self,width=12,batch=64,threads=64):
  if width not in (4,8,12,16,20,24,32)or batch<1 or threads not in (32,64,128,256):raise ValueError('Unsupported tile')
  torch.cuda.init()
  torch.cuda.set_per_process_memory_fraction(min(.95,3.3*2**30/torch.cuda.get_device_properties(0).total_memory))
  torch.empty(1,device='cuda')
  self.width=width;self.batch=batch;self.threads=threads
  self.nv,self.lib=_libs()
  major,minor=torch.cuda.get_device_capability()
  ptx=compile_local(self.nv,major*10+minor,width)
  self.module=C.c_void_p();self.function=C.c_void_p()
  check(self.lib.cuModuleLoadData(C.byref(self.module),ptx),'load')
  check(self.lib.cuModuleGetFunction(C.byref(self.function),self.module,b'affine'),'lookup')
  self.scratch=None
 def run(self,queries,donors,matrix,open=11,extend=1,max_cells=8000000000,callback=None):
  nq=len(queries);nd=len(donors)
  qlen=np.array([len(q)for q in queries],'i4');dlen=np.array([len(d)for d in donors],'i4')
  assert min(qlen.min(),dlen.min())>0 and matrix.shape[0]==matrix.shape[1]<=64
  assert int(matrix.max())*min(int(qlen.max()),int(dlen.max()))<32767
  assert 0<extend<=open<127
  qstride=(int(qlen.max())+self.width-1)//self.width*self.width
  dstride=((nd+31)//32)*32;dmax=int(dlen.max())
  q=np.full((nq,qstride),64,'u1');d=np.zeros((dstride,dmax),'u1')
  for i,x in enumerate(queries):q[i,:len(x)]=x
  for i,x in enumerate(donors):d[i,:len(x)]=x
  assert int(d.max())<len(matrix)
  assert not np.any((q!=64)&(q>=len(matrix)))
  mat=np.full((65,64),-32,'i1');mat[:len(matrix),:len(matrix)]=matrix
  def gpu(x):return torch.from_numpy(np.ascontiguousarray(x)).cuda()
  args=[gpu(x)for x in (q,d.T,qlen,dlen,mat)]
  limit=min(nq,self.batch,2**28//(dstride*dmax))
  need=limit*dstride*dmax
  if self.scratch is None or self.scratch.numel()<need:
   self.scratch=torch.empty(need,dtype=torch.int32,device='cuda')
  assert need>0 and need<2**31 and qstride*nq<2**31
  result=torch.empty((nq,nd),device='cuda',dtype=torch.int16)
  args.extend([self.scratch,result])
  stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
  pointers=[C.c_void_p(t.data_ptr())for t in args]
  first=0;cols=int(dlen.sum())
  while first<nq:
   use=min(limit,nq-first)
   while use>1 and int(qlen[first:first+use].sum())*cols>max_cells:use=max(1,int(use*.72))
   vals=[*pointers,*[C.c_int(v)for v in (qstride,dstride,dmax,nd,first,open,extend)]]
   params=(C.c_void_p*len(vals))(*[C.addressof(x)for x in vals])
   check(self.lib.cuLaunchKernel(self.function,(nd+self.threads-1)//self.threads,use,1,
        self.threads,1,1,0,stream,params,None),'launch')
   torch.cuda.current_stream().synchronize()
   first+=use
   if callback:callback(first,nq)
  v=result.cpu().numpy()
  assert (v>=0).all()
  return v
 def close(self):
  torch.cuda.synchronize()
  if self.module:check(self.lib.cuModuleUnload(self.module),'unload')
  self.module=None;self.scratch=None
