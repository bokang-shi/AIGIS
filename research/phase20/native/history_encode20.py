"""Request-local staging experiment. All learned and shape-sensitive calls have one query.

Only pure neighbour scans and reads of immutable reference vectors are scheduled
across multiple molecules. No historical query slate, forecast, or label lookup.
"""
from pathlib import Path
from copy import copy
import argparse,gc,os,time,shutil
import numpy as np
from contract20 import Config,sha,ident,need,codec,combine,durable,select,check
from resolved20 import Resolved,metadata,normalize
from source_kernels20 import Standard,_index
from tanimoto20 import nearest
from history_vectors20 import Archive,ITEM_BYTES
from emit20 import GiB,Headroom,available,validate,log,load_lines
from encode20 import package,_Request,issue
from deterministic20 import check_encoder,check_smiles

SPEC='history-vectors-singleton-v1'

class Scans:
    """Exact native integer matching. No batched ranking or neural calls."""
    def __init__(self,source,packed):
        from aigis.phase15._stack import rapid
        need(source.exact and source.fixed,'The reference method must be enabled')
        self.source=source
        self.packed=packed
        self.hits,self.wide=source.core.retrieve(packed)
        for k in ('B','C','P23'):
            with source._reference(k)as ref:
                d=nearest(rapid,ref,packed,source.core.threads)
                need(not np.shares_memory(d,ref[1]),'Borrowed Morgan distance')
            need(np.max(np.abs(d-self.hits[k]['tanimoto']))<=2**-22,'Unexpected distance')
            self.hits[k]['tanimoto']=d

    def at(self,j,five):
        ix=np.array([j])
        np.testing.assert_array_equal(self.packed[ix],five)
        branch=copy(self.source.core)
        def one(value):
            np.testing.assert_array_equal(value,five)
            return _index(self.hits,ix),_index(self.wide,ix)
        branch.retrieve=one
        # Tanimoto already corrected before splitting. Run all predictions
        # with exactly one input and the production internal padding.
        call=Standard(branch,exact=False,fixed=True,trace=self.source.trace)
        return call(five)

class Request:
    """A pending original molecule with independently constructed nominees."""
    def __init__(self,entry,s,index,scans):
        self.words=[s]
        self.x=x=entry.encoder.encode(self.words)
        self.m,self.hits=scans.at(index,x.packed)
        self.mol=_Request(entry.encoder.predict(x,self.m['wide_rank'],self.m['aigis_expand']))
        self.coords=entry.proposal.propose(x.packed,self.m,self.mol)
        self.targets=self.coords[1]

    def finish(self,e,store,rows):
        q,t,h,*_,bio=self.coords
        need(self.mol.memo is None,'Single use only')
        self.mol.memo=(q.copy(),t.copy(),store.project(rows,self.x.graph,q,t))
        data,ev=e.proposal.first(self.x.packed,self.m,self.hits,self.mol,self.coords)
        packet,primary=e.base.rank(self.m,q,t,h,data,ev,bio,self.mol,development=True)
        return package(self.words,self.x,packet,primary)

def stage(model,words,packed,limit):
    entry=model.default
    need(model.config.fold is None,'Frozen service only')
    need(len(words)==len(packed),'Payload size mismatch')
    torch=model.torch
    model.panels=[]
    with torch.cuda.device(model.device),torch.inference_mode(),model.matmul('high'):
        scans=Scans(entry.branches,packed)
        model.event('scanned',len(words))
        work=[]
        for j,s in enumerate(words):
            need(available()>=2.8*GiB,'Headroom before single proposal')
            work.append(Request(entry,s,j,scans))
            model.event('proposed',j+1)
        del scans
        trial=Archive(entry.encoder)
        model.event('historical bank validated')
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info()
        threshold=int(min(free,.75*total-torch.cuda.memory_allocated()))-int(1.8*GiB)
        budget=min(int(limit*GiB),threshold)
        need(budget>0,'Insufficient graph memory')
        parts=[];manifest=[];watermark=0
        for left,right,a,b in trial.groups([s.targets for s in work],budget):
            need(available()>=2.5*GiB and left==watermark,'Headroom before historical read')
            info={'start':left,'end':right,'C_P23':len(a),'W':len(b),'bytes':int((len(a)+len(b))*ITEM_BYTES)}
            model.event('staging',info)
            mark=time.monotonic()
            rows=trial.stage(a,b)
            info['read_seconds']=round(time.monotonic()-mark,4)
            model.event('staged',info['read_seconds'])
            for j in range(left,right):
                need(available()>=2.*GiB,'Headroom before independent prediction')
                parts.append(work[j].finish(entry,trial,rows))
                model.event('ranked',j+1)
            del rows
            torch.cuda.empty_cache()
            info['group_seconds']=round(time.monotonic()-mark,4)
            manifest.append(info)
            watermark=right
        need(watermark==len(words)==len(model.panels)==len(parts),'Lost requests')
    return combine(parts),dict(budget=int(budget),groups=manifest)

def run(config,source,home,launch=False,limit=5.5,initial=6.8):
    need(not home.exists() and home.parent.is_dir() and shutil.disk_usage(home.parent).free>GiB,
         'Prepare a fresh request folder')
    need(0<limit<=6.0 and initial>=6.,'Resource bounds')
    check_encoder()
    config.install()
    original=load_lines(source)
    words=normalize(original)
    check_smiles(words)
    need(words==original,'Run the approved canonical preprocessing first')
    proof,words,packed=validate(config,words)
    refs=metadata(1,False)
    refs.update(algorithm=SPEC,local={k:sha(Path(__file__).with_name(k+'.py'))
                for k in ['history_encode20','history_vectors20','deterministic20']})
    key=dict(source=sha(source),resources=refs,held_role=None,paired=False)
    log('Verified',len(original),key['source'])
    if not launch:return
    need(available()>=initial*GiB,'Insufficient host memory at start')
    start=time.monotonic()
    with Headroom()as peak:
        def event(*args):log(*args,'spare GiB',round(available()/GiB,3))
        model=Resolved(config,event=event)
        packet,groups=stage(model,words,packed,limit)
        np.testing.assert_array_equal(packed,packet['fp'])
        need(words==packet['input_smiles'].tolist(),'Request order')
        need(model.reader.rows==sum(s['W']for s in groups['groups'])>0,'Wrong W population')
        branches={k:np.concatenate([p[k] for p in model.panels])for k in model.panels[0]}
        home.mkdir(exist_ok=False)
        with (home/'branches.npz').open('xb')as stream:
            np.savez_compressed(stream,**branches)
        seconds=round(time.monotonic()-start,4)
        seen={};duplicates=[]
        for i,s in enumerate(words):
            if s in seen:
                a=codec.identity(select(packet,[seen[s]]));b=codec.identity(select(packet,[i]))
                need(a==b,'Repeat not exact')
                duplicates.append(dict(rows=[seen[s],i],different=[]))
            else:seen[s]=i
        out=home/'frozen';out.mkdir()
        card=issue(out,packet,config,dict(proof,algorithm=SPEC,code=ident(refs)),kind=SPEC,seconds=seconds)
        receipt=dict(key=key,groups=groups,seconds=seconds,labels=0,molecules=len(words),
            minimum_free_host=peak.minimum,peak_cuda=int(model.torch.cuda.max_memory_allocated()),
            molecular_reads=model.reader.rows,branches=sha(home/'branches.npz'),
            versions=dict(numpy=np.__version__,torch=str(model.torch.__version__),
                device=str(model.torch.cuda.get_device_name()),cuda=str(model.torch.version.cuda)),
            roles=dict(frozen=dict(request=sha(out/'request.json'),payload=card['packet']['file'],
                count=len(words),duplicates=duplicates)))
        durable(home/'receipt.json',receipt)
        log('Sealed',sha(home/'receipt.json'),seconds)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--request',nargs=2,required=True,type=Path)
    p.add_argument('--launch',action='store_true')
    p.add_argument('--budget',type=float,default=5.5)
    p.add_argument('--headroom',type=float,default=6.8)
    a=p.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1,user_api='blas'):
        run(Config.read(a.config).role(None),*a.request,a.launch,a.budget,a.headroom)
