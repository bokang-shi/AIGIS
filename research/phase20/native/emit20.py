"""Submit fresh user-specified chemistry to an isolated native CUDA encoder.

No test predictions or target labels are accepted. Diagnostic paired mode shares
only the molecular and historical evidence computed for this input batch.
"""
from pathlib import Path
import argparse,os,sys,time,gc,json,threading,shutil
import numpy as np
from contract20 import Config,inputs,codec,sha,check,durable,need,select,combine
from encode20 import Encoder,issue
START=time.monotonic()
GiB=2**30
def log(*args):
    print('ENCODE',round(time.monotonic()-START,3),*args,flush=True)

def available():
    if os.name=='nt':
        import psutil
        return int(psutil.virtual_memory().available)
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise RuntimeError('Memory counter unavailable')
class Headroom:
    def __init__(self):
        self.minimum=available();self.close=threading.Event()
        self.monitor=threading.Thread(target=self.observe,daemon=True)
    def observe(self):
        while not self.close.wait(.25):
            self.minimum=min(self.minimum,available())
    def __enter__(self):self.monitor.start();return self
    def __exit__(self,*a):self.close.set();self.monitor.join()

def validate(config,texts):
    config.install()
    proof=config.verify()
    texts=inputs(texts)
    need(np.__version__=='2.4.6'and 0<len(texts)<=160,'Use the expected front-end version, 1–160 raw inputs')
    from aigis.phase15.molecular.encoders import structures
    packed=structures(texts)[0]
    need(packed.shape==(len(texts),5,256)and packed.dtype==np.uint8,'Molecular view mismatch')
    return proof,texts,packed

def load_lines(path):
    with Path(path).open(encoding='utf8')as f:
        lines=f.read().splitlines()
    need(lines and not any(not x.strip()for x in lines),'Need one SMILES on every input line')
    return lines

def run(config,strings,folder,*,launch=False,paired=False,fixed=False,event=None,host_gib=9.7,
        free_gib=2.5,throughput_width=0,make=Encoder):
    folder=Path(folder)
    proof,strings,packed=validate(config,strings)
    need(not folder.exists(),'Use an unused output directory')
    need(not paired or config.fold is not None,'Paired analysis requires explicitly naming the omission role')
    need(not fixed or not paired,'Use one isolated selection mode for shape-stable prediction')
    need(not throughput_width or not fixed,'Use either single or batch requests')
    log('Validated',len(strings),'molecules,',proof['files'],'assets',config.mode,config.fold)
    if not launch:return
    need(available()>=host_gib*GiB,'Insufficient headroom for native initialization')
    need(shutil.disk_usage(folder.parent).free>512*2**20,'Insufficient space for request')
    folder.mkdir()
    def trace(*v):
        log(*v,'free GiB',round(available()/GiB,3))
        if event is not None:event(*v)
    with Headroom()as monitor:
        model=make(config,event=trace)
        chunk=1 if fixed else throughput_width or len(strings)
        roles=[None,config.fold] if paired else [config.fold]
        collected={r:[] for r in roles}
        fragments={}
        trace('starting',chunk,roles)
        for i in range(0,len(strings),chunk):
            gc.collect()
            need(available()>(free_gib+.5)*GiB,'Insufficient free memory for next call')
            batch=strings[i:i+chunk]
            before=time.monotonic()
            if paired:states=model.compare_roles(batch,roles)
            else:states={config.fold:model.batch(batch)}
            for role,state in states.items():
                np.testing.assert_array_equal(state['fp'],packed[i:i+chunk])
                need(state['input_smiles'].tolist()==batch,'Request order mismatch')
                need(model.reader.rows and model.reader.highest<=2048,'Bad graph reader')
                collected[role].append(state)
            fragments[i]=dict(count=len(batch),seconds=round(time.monotonic()-before,3))
            trace('completion',i,len(batch),monitor.minimum/GiB)
            need(available()>=free_gib*GiB,'Do not start another chunk without sufficient free RAM')
        runs={}
        elapsed=round(time.monotonic()-START,3)
        for role,parts in collected.items():
            policy=config.role(role)
            sub=folder/policy.mode;sub.mkdir()
            joint=combine(parts)
            # The full per-molecule identity includes its input text, sparse rows
            # and every downstream feature, not just its primary fingerprint.
            same={};changes=[]
            for j,name in enumerate(strings):
                if name in same:
                    l,r=codec.identity(select(joint,[same[name]])),codec.identity(select(joint,[j]))
                    changes.append(dict(rows=[same[name],j],different=[x for x in sorted(l)if l[x]!=r[x]]))
                else:same[name]=j
            if fixed:need(all(not row['different']for row in changes),'Independent duplicate changed')
            issue(sub,joint,policy,proof,kind='single'if fixed else 'variable',seconds=elapsed)
            runs[policy.mode]=dict(request=sha(sub/'request.json'),count=len(strings),
                     payload=sha(sub/'input.npz'),duplicates=changes)
    total=round(time.monotonic()-START,3)
    state=dict(source=sha(__file__),approval='raw molecules only',outcomes=0,molecules=len(strings),roles=runs,
           seconds=total,calls=fragments,peak_cuda=int(model.torch.cuda.max_memory_allocated()),
           minimum_free_host=monitor.minimum,graph_rows=model.reader.rows,graph_reads=model.reader.reads,
           highest=model.reader.highest,numpy=np.__version__,torch=str(model.torch.__version__),
           device=model.torch.cuda.get_device_name(),kind='paired'if paired else'ordinary')
    durable(folder/'receipt.json',state)
    log('Closed',sha(folder/'receipt.json'),total,'seconds',state['peak_cuda'])
    return state

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--launch',action='store_true')
    p.add_argument('--held',type=int,choices=range(4))
    p.add_argument('--compare',action='store_true',help='Diagnostic companion to --held')
    p.add_argument('--variable',action='store_true',help='Reproduce the original variable-batch algorithm')
    p.add_argument('--width',type=int,default=0)
    p.add_argument('--headroom',type=float,default=9.7)
    args=p.parse_args()
    need(args.width>=0 and args.width<=160,'Bad width')
    config=Config.read(args.config)
    if args.held is not None:config=config.role(args.held)
    if args.compare:need(args.variable,'Use variable-batch for role diagnosis')
    return run(config,load_lines(args.input),args.output,launch=args.launch,paired=args.compare,
                  fixed=not args.variable,host_gib=args.headroom,throughput_width=args.width)
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1,user_api='blas'):main()

