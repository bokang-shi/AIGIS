"""Shape-stable historical nomination, followed by direct molecular evidence.

This module is for the installed CUDA front end. It consumes no saved
query activations. Neither roster row IDs nor target labels are arguments.
The independent path remains a per-molecule model. Fixed-width branch tiles
supply only local copies of the first input to the otherwise unused slots.
"""
from pathlib import Path
import argparse,gc,json,os,time,shutil
from copy import copy
import numpy as np
from contract20 import Config,need,sha,ident,combine,inputs,select,codec,durable
from bounded20 import BoundedEncoder
from emit20 import GiB,Headroom,log,available,validate,load_lines
from encode20 import issue

WIDTH=160
SCHEME='canonical-160-high-v1'
def _index(tree,ix):
    if isinstance(tree,dict):return {k:_index(v,ix)for k,v in tree.items()}
    need(isinstance(tree,np.ndarray),'Input must be a NumPy array')
    return tree[ix]

def canonical_branches(core,packed,hits,broad,*,trace=None):
    """Preserve native retrieval exactly. Only reset the neural tile shape."""
    count=len(packed)
    need(count and packed.shape==(count,5,256)and packed.dtype==np.uint8,'Unexpected molecular representation')
    pieces=[]
    for offset in range(0,count,WIDTH):
        n=min(count-offset,WIDTH)
        ids=np.full(WIDTH,offset,dtype=np.intp)
        ids[:n]=np.arange(offset,offset+n)
        candidate=core.nominate(packed[ids],_index(hits,ids),_index(broad,ids))
        if trace is not None:trace(offset,n,candidate)
        pieces.append({k:v[:n].copy()for k,v in candidate.items()})
    need(all(p.keys()==pieces[0].keys()for p in pieces),'Inconsistent branch columns')
    return {k:np.concatenate([p[k]for p in pieces])for k in pieces[0]}

class CanonicalEncoder(BoundedEncoder):
    """Install once in a private process. Do not interleave multiple callers."""
    def __init__(self,config,*,event=None):
        need(os.getenv('NVIDIA_TF32_OVERRIDE')in(None,'1'),'High-precision archive kernels require TF32 support')
        super().__init__(config,event=event)
        self.kernel_trace=[]
        b=self.default.branches
        def trace(offset,n,values):
            self.kernel_trace.append(dict(offset=offset,count=n,
                fields={k:codec.digest(v[:n])for k,v in values.items()},
                repeated_slots={k:int((v[n:]!=v[0]).sum())for k,v in values.items()}))
        c=copy(b)
        c.nominate=lambda x,h,w:canonical_branches(b,x,h,w,trace=trace)
        self.default.branches=c
        self.event('Canonical branch shape',WIDTH)
    def stream(self,texts,chunk=WIDTH):
        """Independent molecular computation. Uses the validated fixed 160-wide branches."""
        words=inputs(texts)
        need(type(chunk)is int and 1<=chunk<=WIDTH,'Use raw chunks of 1 to 160 compounds')
        out=[]
        for i in range(0,len(words),chunk):
            out.append(self.batch(words[i:i+chunk]))
        return combine(out)

def resources(config):
    src=Path(__file__).parent
    files=('bounded20','encode20','contract20','canonical20','emit20')
    return dict(algorithm=SCHEME,branch_width=WIDTH,policy='high',
                tf32_override=os.getenv('NVIDIA_TF32_OVERRIDE'),source={f:sha(src/(f+'.py'))for f in files},
                runtime=config.device)

def run_many(config,jobs,*,launch=False,paired=False,min_initial=6.75,min_spare=2.,resume=False):
    """Keep only model weights and immutable banks between independent requests.

    Strict resumption skips only a prior completed request with identical
    inputs, omission role, canonical kernel policy and code fingerprints.
    """
    from contract20 import read_request
    need(jobs and(not paired or config.fold is not None),'Declare requests and the omitted role')
    meta=resources(config)
    todo=[]
    seen=set()
    for source,folder in jobs:
        dest=Path(folder).resolve();label=dest.name
        need(dest not in seen,'Duplicate output location')
        seen.add(dest)
        words=load_lines(source)
        key=dict(resources=meta,source=sha(source),held_role=config.fold,paired=bool(paired))
        if dest.exists():
            need(resume and (dest/'receipt.json').is_file(),'Refuse to write to an existing location')
            info=json.loads((dest/'receipt.json').read_text())
            need(key==info['key'],'Mismatched resumption metadata')
            for mode,row in info['roles'].items():
                need(row['request']==sha(dest/mode/'request.json'),'Incomplete previous request')
                prefix,received=read_request(dest/mode)
                need(prefix['input_smiles'].tolist()==words and mode==received['mode'] and
                     received['fold']==(config.fold if mode=='held'else None),'Mismatched returned inputs')
            log('Verified prior result',label)
            continue
        proof,texts,packed=validate(config,words)
        todo.append((dest,texts,packed,proof,key))
        log('Checked',label,len(texts),config.mode,config.fold)
    if not launch or not todo:return
    need(available()>=min_initial*GiB,'Insufficient free RAM before starting CUDA')
    def status(*args):log(*args,'GiB free',round(available()/GiB,3))
    initial=time.monotonic()
    with Headroom()as meter:
        model=CanonicalEncoder(config,event=status)
        torch=model.torch
        status('Open',len(todo))
        for number,(folder,texts,packed,proof,key)in enumerate(todo):
            gc.collect()
            need(available()>=(min_spare+1.)*GiB,'Insufficient RAM to start another chunk')
            need(shutil.disk_usage(folder.parent).free>512*2**20,'Disk headroom lost')
            before=time.monotonic()
            reads0,rows0=model.reader.reads,model.reader.rows
            model.kernel_trace.clear()
            status('Begin',number,folder.name,len(texts))
            torch.cuda.reset_peak_memory_stats()
            if paired:
                states=model.compare_roles(texts,[None,config.fold])
            else:
                states={config.fold:model.batch(texts)}
            elapsed=round(time.monotonic()-before,4)
            need(available()>=min_spare*GiB and model.reader.rows>rows0,'Check host headroom and graph evidence')
            need(len(model.kernel_trace)==1,'One branch tile per request required')
            stamp=dict(key=key,labels=0,molecules=len(texts),runtime=round(time.monotonic()-initial,4),
                       seconds=elapsed,peak_cuda=int(torch.cuda.max_memory_allocated()),
                       minimum_free_host=meter.minimum,graph_reads=model.reader.reads-reads0,
                       graph_rows=model.reader.rows-rows0,high_water=max(0,model.reader.highest),
                       versions=dict(numpy=np.__version__,torch=str(torch.__version__),
                         device=str(torch.cuda.get_device_name()),cuda=str(torch.version.cuda)),
                       branches=model.kernel_trace[0],roles={})
            folder.mkdir(exist_ok=False)
            for role,payload in states.items():
                np.testing.assert_array_equal(payload['fp'],packed)
                need(payload['input_smiles'].tolist()==texts,'Input order changed in the worker')
                same={};dups=[]
                for j,name in enumerate(texts):
                    if name not in same:same[name]=j;continue
                    a=codec.identity(select(payload,[same[name]]))
                    b=codec.identity(select(payload,[j]))
                    dups.append(dict(rows=[same[name],j],different=[k for k in sorted(a)if a[k]!=b[k]]))
                cfg=config.role(role)
                sub=folder/cfg.mode;sub.mkdir()
                item=issue(sub,payload,cfg,dict(proof,algorithm=SCHEME,code=ident(meta)),
                           kind=SCHEME,seconds=elapsed)
                stamp['roles'][cfg.mode]=dict(request=sha(sub/'request.json'),count=len(texts),
                      duplicates=dups,payload=item['packet']['file'])
            durable(folder/'receipt.json',stamp)
            status('Sealed',folder.name,sha(folder/'receipt.json'),elapsed,stamp['peak_cuda'])
            del payload,states
        status('Finished',len(todo))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--request',nargs=2,metavar=('SMI','OUTPUT'),action='append',required=True)
    p.add_argument('--held',type=int,choices=range(4))
    p.add_argument('--launch',action='store_true')
    p.add_argument('--compare',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--headroom',type=float,default=6.75)
    opts=p.parse_args()
    cfg=Config.read(opts.config).role(opts.held)
    run_many(cfg,opts.request,launch=opts.launch,paired=opts.compare,
             resume=opts.resume,min_initial=opts.headroom)
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1,user_api='blas'):main()

