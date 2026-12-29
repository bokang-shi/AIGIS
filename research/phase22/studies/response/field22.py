"""Fit endpoint-specific pharmacology from molecule-kernel coordinates and censored assays."""
import os,time,sys,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
import fraction22 as f
import landmark22 as m
from fraction22 import ROOT,BASE,SCR,CHANNELS,T,Q,sha,note,log,ARMS
from landmark22 import THREADS,PLAN,PREVIOUS
class Field(nn.Module):
    def __init__(self,documents,w=112):
        super().__init__()
        def affine(a,b):return nn.Sequential(nn.Linear(a,b,bias=False),nn.LayerNorm(b),nn.SiLU())
        self.lig=nn.Sequential(affine(960,224),nn.Dropout(.16),nn.Linear(224,w),nn.LayerNorm(w))
        self.bio=nn.Sequential(affine(192,160),nn.Dropout(.1),nn.Linear(160,w))
        self.owner=nn.Embedding(T,w)
        self.endpoint=nn.Embedding(4,w)
        self.lane=nn.Linear(w,w*2,bias=False)
        self.lateral=nn.Linear(w,w,bias=False)
        self.combine=nn.Sequential(affine(3*w,192),nn.Dropout(.15),nn.Linear(192,w),nn.LayerNorm(w))
        self.emit=nn.Sequential(nn.SiLU(),nn.Linear(w,6))
        self.origin=nn.Embedding(documents,1)
        self.category=nn.Embedding(2,1)
        nn.init.zeros_(self.origin.weight)
        nn.init.zeros_(self.category.weight)
    def encode(self,x):return self.lig(x)
    def targets(self,bio):return self.owner.weight+.83*self.bio(bio)
    def predict(self,x,p,e):
        shift,self_gate=self.lane(self.endpoint(e)).chunk(2,1)
        h=(x*p)*(1.+.45*self_gate.tanh())
        z=self.combine(torch.cat((h,x+shift,p+.48*shift),1))
        return self.emit(z+.24*self.lateral(h))
    def forward(self,x,p,e):return self.predict(self.encode(x),p,e)
def coordinates(d,idx):return d.representation[idx]
def rep(d,label):
    root=ROOT/'results/response'/label
    card=root/'verified.json';rec=json.loads(card.read_bytes())
    assert rec['worker']==sha(Path(m.__file__))and rec['plan']==sha(PLAN)and rec['history']==d.pin and not rec['labels']
    data=np.empty((d.n+Q,960),'f')
    for j,part in enumerate(rec['views']):
        p=SCR/label/f'view{j}.npy'
        assert part['view']==j and part['rank']==192 and sha(p)==part['coordinates']
        assert sha(root/f'view{j}.npz')==part['transform']
        data[:,j*192:(j+1)*192]=np.load(p,allow_pickle=False)
    assert len(rec['views'])==5 and np.isfinite(data).all()
    d.representation=torch.from_numpy(data)
    return sha(card)
def fit(inputs,features,tag,arm,seed,epochs):
    start=time.monotonic();assert sha(Path(f.__file__))==PREVIOUS
    seed=int(seed);epochs=int(epochs)
    torch.set_num_threads(THREADS);torch.set_num_interop_threads(1)
    d=f.history(inputs,'cpu')
    del d.x
    d.x=torch.empty(0)
    mapping=rep(d,features)
    # f.trial and f.all_pairs both request the same representation by chemical address.
    f.decode=coordinates
    target=BASE/tag/f'{arm}_{seed}';target.mkdir(parents=True,exist_ok=True)
    work=SCR/tag/f'{arm}_{seed}';work.mkdir(parents=True,exist_ok=True)
    card=target/'issued.json';cursor=target/'progress.json'
    config=dict(inputs=inputs,source=sha(Path(__file__)),data=d.pin,seed=seed,arm=arm,number=features,projection=mapping,
                plan=sha(PLAN),settings=list(ARMS[arm]),epochs=epochs,parent=PREVIOUS,threads=THREADS)
    if card.exists():
        closed=json.loads(card.read_bytes());assert closed['cfg']==config
        for fname,h in closed['archive'].items():assert sha(work/fname)==h
        for fname,h in closed['checkpoints'].items():assert sha(target/fname)==h
        return
    torch.manual_seed(seed)
    net=Field(d.nsource)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.018,foreach=True)
    begin=1;losses=[];files={}
    if cursor.exists():
        status=json.loads(cursor.read_bytes());assert status['cfg']==config
        files=status['checkpoints'];last=target/status['latest']
        assert sha(last)==files[last.name]
        state=torch.load(last,weights_only=True,map_location='cpu')
        net.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['rng'])
        begin=state['epoch']+1;losses=state['log']
    log('START',arm,seed,begin,round(time.monotonic()-start,2))
    for epoch in range(begin,epochs+1):
        net.train();history=[]
        for k,batch in enumerate(torch.randperm(d.a).split(f.BS)):
            progress=(epoch-1+k*f.BS/d.a)/epochs
            for g in opt.param_groups:g['lr']=.000075+.00225*min(.24+progress*15.,1.)*(1.-progress)**.72
            opt.zero_grad(set_to_none=True)
            obj,terms=f.trial(net,d,batch,ARMS[arm])
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step();history.append(terms)
            if epoch==begin and k in (0,15,63):
                log('BATCH',k,round(float(obj.detach()),4),round(time.monotonic()-start,2))
        measures=torch.stack(history).mean(0).tolist()
        assert np.isfinite(measures).all()
        losses.append(measures)
        log('EPOCH',arm,seed,epoch,np.round(measures,4).tolist(),round(time.monotonic()-start,2))
        if epoch in {2,6,12,epochs}:
            file=target/f'epoch{epoch}.pt';tmp=file.with_suffix('.partial')
            torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),epoch=epoch,log=losses),tmp)
            tmp.replace(file);files[file.name]=sha(file)
            note(cursor,dict(cfg=config,latest=file.name,checkpoints=files))
    restored=Field(d.nsource)
    final=target/f'epoch{epochs}.pt'
    restored.load_state_dict(torch.load(final,weights_only=True,map_location='cpu')['model'])
    net.eval();restored.eval()
    with torch.no_grad():
        probe=coordinates(d,torch.arange(137));assert torch.equal(net.encode(probe),restored.encode(probe))
    grid=f.all_pairs(restored,d,ARMS[arm])
    path=work/f'epoch{epochs}.npy';tmp=path.with_suffix('.partial')
    with tmp.open('wb')as h:np.save(h,grid)
    tmp.replace(path)
    info=dict(cfg=config,checkpoints=files,archive={path.name:sha(path)},program=os.environ['REL'],job=os.environ['PBS_JOBID'],
              order=CHANNELS,training=losses,held_labels=False,seconds=time.monotonic()-start,version=str(torch.__version__))
    log('VALID',arm,seed,note(card,info))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):fit(*sys.argv[1:])
