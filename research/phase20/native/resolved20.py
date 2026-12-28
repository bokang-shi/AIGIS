"""Direct molecular encoding with exact historical Morgan distance arithmetic.

No query key, archived response or score is required. The default independent
serving contract uses canonical isomeric strings and one-row computations.
Larger physical tiles are a distinct, faster diagnostic option. A full
upstream installation remains mandatory for every call.
"""
from pathlib import Path
import argparse,gc,os,time,shutil
import numpy as np
from bounded20 import BoundedEncoder
from contract20 import Config,codec,check,sha,need,select,ident,inputs,combine,durable,read_request
from emit20 import validate,log,available,GiB,Headroom,load_lines
from encode20 import issue
from source_kernels20 import WIDTHS,Standard

SPEC='direct-morgan-source-v1'
def normalize(words,*,preserve=False):
    from rdkit import Chem
    parsed=inputs(words)
    if preserve:return parsed
    out=[]
    for s in parsed:
        molecule=Chem.MolFromSmiles(s)
        need(molecule is not None and molecule.GetNumAtoms()>0,'Unrecognized input')
        canonical=Chem.MolToSmiles(molecule,isomericSmiles=True,canonical=True)
        need(canonical and Chem.MolToSmiles(Chem.MolFromSmiles(canonical),isomericSmiles=True,canonical=True)==canonical,
             'Ambiguous canonicalization')
        out.append(canonical)
    return out

def metadata(width,preserve):
    p=Path(__file__).resolve().parent
    from rdkit import rdBase
    return dict(algorithm=SPEC,encoding=width,canonical=not preserve,tiles=WIDTHS,
        rdkit=rdBase.rdkitVersion,distance='maximum Tanimoto on primary view',
        source={k:sha(p/f'{k}.py') for k in ('resolved20','bounded20','contract20','encode20',
                                          'emit20','source_kernels20','tanimoto20')})

class Resolved(BoundedEncoder):
    def __init__(self,config,*,event=None):
        need(os.getenv('NVIDIA_TF32_OVERRIDE') in (None,'1'),'Use the historical CUDA numerical policy')
        super().__init__(config,event=event)
        self.panels=[]
        self.default.branches=Standard(self.default.branches,trace=self.trace)
    def trace(self,m):
        self.panels.append({k:v.copy()for k,v in m.items()})
    def issue(self,words,*,paired=False,width=1):
        need(type(width)is int and 1<=width<=160,'Molecular tile must be in 1..160')
        need(not paired or self.config.fold is not None,'No omitted role')
        roles=[None,self.config.fold] if paired else [self.config.fold]
        parts={k:[]for k in roles}
        self.panels=[]
        for start in range(0,len(words),width):
            need(available()>=2.8*GiB,'Insufficient host memory for the next tile')
            scope=words[start:start+width]
            outputs=self.compare_roles(scope,roles)
            for k in roles:parts[k].append(outputs[k])
        return {k:combine(v)for k,v in parts.items()}
    def predict(self,smiles):
        """Canonical independent API for a single SMILES or a sequence."""
        return self.issue(normalize(smiles))[self.config.fold]

def run(config,work,*,launch=False,paired=False,preserve=False,initial=6.8):
    config.install()
    tasks=[];folders=set()
    for src,dest,span in work:
        dest=Path(dest);width=int(span)
        need(1<=width<=160 and not dest.exists()and dest not in folders,'Invalid request')
        folders.add(dest)
        source=load_lines(src)
        words=normalize(source,preserve=preserve)
        proof,words,packed=validate(config,words)
        key=dict(resources=metadata(width,preserve),source=sha(src),held_role=config.fold,paired=paired)
        tasks.append((dest,width,proof,packed,words,key))
        log('Verified',dest.name,len(words),width)
    if not launch:return
    need(available()>=initial*GiB,'Insufficient physical memory before loading the CUDA model')
    def trace(*items):log(*items,'spare GiB',round(available()/GiB,3))
    begin=time.monotonic()
    with Headroom()as peak:
        model=Resolved(config,event=trace)
        for dest,width,proof,packed,words,key in tasks:
            need(not dest.exists() and shutil.disk_usage(dest.parent).free>GiB,'Not enough disk space')
            start=time.monotonic()
            model.torch.cuda.reset_peak_memory_stats()
            before=model.reader.rows
            states=model.issue(words,width=width,paired=paired)
            need(model.reader.rows>before and available()>=2.*GiB,'Verify molecular history or RAM')
            sec=round(time.monotonic()-start,4)
            matrix={k:np.concatenate([p[k]for p in model.panels])for k in model.panels[0]}
            need(all(len(v)==len(words)for v in matrix.values()),'Length changed')
            dest.mkdir(exist_ok=False)
            with (dest/'branches.npz').open('xb')as stream:np.savez_compressed(stream,**matrix)
            manifest=dict(key=key,labels=0,molecules=len(words),seconds=sec,total=round(time.monotonic()-begin,4),
                      minimum_free_host=peak.minimum,peak_cuda=int(model.torch.cuda.max_memory_allocated()),
                      molecular_reads=model.reader.rows-before,branches=sha(dest/'branches.npz'),roles={},
                      versions=dict(numpy=np.__version__,torch=str(model.torch.__version__),
                         device=str(model.torch.cuda.get_device_name()),cuda=str(model.torch.version.cuda)))
            for role,packet in states.items():
                np.testing.assert_array_equal(packed,packet['fp'])
                need(packet['input_smiles'].tolist()==words,'Lost request order')
                repeated=[];seen={}
                for j,s in enumerate(words):
                    if s not in seen:seen[s]=j;continue
                    a=codec.identity(select(packet,[seen[s]]));b=codec.identity(select(packet,[j]))
                    repeated.append(dict(rows=[seen[s],j],different=[k for k in a if a[k]!=b[k]]))
                need(width!=1 or all(not r['different']for r in repeated),'Identical singleton changed')
                cfg=config.role(role)
                target=dest/cfg.mode;target.mkdir()
                record=issue(target,packet,cfg,dict(proof,algorithm=SPEC,code=ident(key['resources'])),
                         kind=SPEC,seconds=sec)
                manifest['roles'][cfg.mode]=dict(request=sha(target/'request.json'),
                    payload=record['packet']['file'],count=len(words),duplicates=repeated)
            durable(dest/'receipt.json',manifest)
            log('Sealed',dest.name,sha(dest/'receipt.json'),sec)
            del packet,states
            gc.collect()
    log('Complete',len(tasks))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--request',nargs=3,metavar=('SMI','OUTPUT','WIDTH'),action='append',required=True)
    p.add_argument('--held',type=int,choices=range(4))
    p.add_argument('--launch',action='store_true')
    p.add_argument('--compare',action='store_true')
    p.add_argument('--preserve',action='store_true',help='For historical reproduction only, keep supplied SMILES exactly')
    p.add_argument('--headroom',type=float,default=6.8)
    a=p.parse_args()
    run(Config.read(a.config).role(a.held),a.request,launch=a.launch,paired=a.compare,
        preserve=a.preserve,initial=a.headroom)
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1,user_api='blas'):main()
