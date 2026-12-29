"""Train the reporting-breadth study from a signed D-only anonymous feature packet.

PyTorch and NumPy only. All scores refer to positions in the archived 24-item
pre-ranking slate. No application truth, labelling service or network input.
"""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import math
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("MKL_NUM_THREADS","2")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARCH=("point","set","breadth")
SEEDS=(18061,35911,75553)
ROLES=(0,1,2,3,4)
STEPS=(10,15,20)
SLATE=24
DIM=340
WIDTH=64
EPOCHS=20
BATCH=128
METHODS=("raw","mild","flat","large")

def sha(file):
    m=hashlib.sha256()
    with Path(file).open("rb")as f:
        for block in iter(lambda:f.read(2**20),b""):
            m.update(block)
    return m.hexdigest()

def save(file,state):
    draft=file.with_suffix(".draft_"+file.suffix[1:])
    if file.suffix==".pt":
        torch.save(state,draft)
    elif file.suffix==".npz":
        with draft.open("wb")as f:
            np.savez_compressed(f,**state)
    elif file.suffix==".json":
        draft.write_text(json.dumps(state,indent=1,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    else:
        raise ValueError(file)
    draft.replace(file)

def restore(path):
    return torch.load(path,map_location="cpu",weights_only=True)

def log(*args):
    print(time.strftime("%FT%TZ",time.gmtime()),*args,flush=True)

class Contact(nn.Module):
    """Two-head interaction over a single drug's unordered candidate set."""
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(WIDTH,3*2*24)
        self.mix=nn.Linear(2*24,WIDTH)
        self.norm=nn.LayerNorm(WIDTH)
        self.drop=nn.Dropout(.12)

    def forward(self,z):
        n,k,d=z.shape
        x=self.qkv(z).reshape(n,k,3,2,24).permute(2,0,3,1,4)
        q,b,v=x.unbind(0)
        att=torch.softmax((q@b.transpose(-1,-2))/math.sqrt(24),dim=-1)
        support=(att@v).transpose(1,2).reshape(n,k,48)
        return self.norm(z+self.drop(self.mix(support)))

class Network(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.broad=kind=="breadth"
        self.input=nn.Sequential(nn.Linear(DIM,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU(),nn.Dropout(.15))
        self.body=nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.SiLU(),nn.Dropout(.12),nn.Linear(WIDTH,WIDTH))
        self.norm=nn.LayerNorm(WIDTH)
        if kind!="point":
            self.contact=Contact()
            self.encoded=nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.SiLU(),nn.Dropout(.1))
        if self.broad:
            self.regime=nn.Linear(WIDTH,3)
        self.readout=nn.Sequential(nn.Linear(WIDTH if kind=="point" else 2*WIDTH,48),nn.SiLU(),
                                  nn.Dropout(.12),nn.Linear(48,3 if self.broad else 1))
        with torch.no_grad():
            self.readout[-1].bias.copy_(torch.tensor([-3.1,-2.4,-1.2] if self.broad else [-2.7]))

    def forward(self,x):
        z=self.input(x)
        z=self.norm(z+self.body(z))
        if self.kind!="point":
            z=self.contact(z)
            pooled=torch.cat([z.mean(1),z.amax(1)],1)
            context=self.encoded(pooled)
            z=torch.cat([z,context[:,None,:].expand(-1,SLATE,-1)],2)
            if self.broad:
                return self.readout(z),self.regime(context)
        return self.readout(z),None

def mixture(logits,h,frequency):
    """Intervene only on the predicted reporting-class prior, never query truth."""
    assert logits.shape[2]==3
    offsets=torch.tensor([0.,.5,1.],device=logits.device)
    weights=torch.softmax(h[:,None,:]-offsets[None,:,None]*frequency.log()[None,None,:],dim=2)
    cond=torch.sigmoid(logits)
    scores=cond@weights.transpose(1,2)
    return torch.cat([scores,cond[:,:,2:3]],dim=2)

def objective(result,y,cls):
    logits,h=result
    if h is None:
        marginal=logits[:,:,0]
        extra=torch.tensor(0.)
    else:
        conditional=logits.gather(2,cls[:,None,None].expand(-1,SLATE,1)).squeeze(2)
        estimated=(torch.sigmoid(logits)*h.softmax(1)[:,None,:]).sum(2)
        marginal=torch.logit(estimated.clamp(1.e-6,1.-1.e-6))
        extra=.35*F.cross_entropy(h,cls)+.65*F.binary_cross_entropy_with_logits(conditional,y,reduction="none").sum(1).mean()
    binary=F.binary_cross_entropy_with_logits(marginal,y,reduction="none").sum(1)
    label=y.bool()
    eligible=label.any(1)
    positive=marginal.masked_fill(~(label|(~eligible)[:,None]),-torch.inf)
    first=(torch.logsumexp(marginal,1)-torch.logsumexp(positive,1))*eligible
    return (binary+.75*first).mean()+extra

def plan_y(count):
    return (count>1).long()+(count>=5).long()

def prove():
    """A permutation-equivariance check and an independent prior-shift calculation."""
    torch.manual_seed(17)
    x=torch.randn(6,SLATE,DIM)
    order=torch.randperm(SLATE)
    p=torch.tensor([.8,.15,.05])
    count=torch.tensor([9,1,3,1,2,20])
    k=plan_y(count)
    y=(torch.rand(6,SLATE)>.9).float()
    y[1]=0.
    for kind in ARCH:
        model=Network(kind).eval()
        z,h=model(x)
        z2,h2=model(x[:,order])
        torch.testing.assert_close(z[:,order],z2,rtol=1.e-5,atol=3.e-6)
        loss=objective((z,h),y,k)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(v.grad).all()for v in model.parameters())
        if h is not None:
            torch.testing.assert_close(h,h2,rtol=1.e-5,atol=3.e-6)
            scores=mixture(z,h,p)
            for j,r in enumerate((0.,.5,1.)):
                weight=h.softmax(1)/p[None,:].pow(r)
                explicit=(torch.sigmoid(z)*weight[:,None,:]).sum(2)/weight.sum(1,keepdim=True)
                torch.testing.assert_close(scores[:,:,j],explicit)
            torch.testing.assert_close(scores[:,:,-1],z[:,:,-1].sigmoid())
    log("objective and equivariance checks passed")

def read_packet(path,digest):
    assert len(digest)==64 and sha(path)==digest
    with np.load(path,allow_pickle=False)as z:
        assert set(z.files)=={"fit","apply","fold","group","total","y"}
        x=z["fit"];q=z["apply"]
        groups=z["group"].ravel()
        k=z["fold"].ravel()
        y=z["y"]
        cnt=z["total"].ravel()
    assert x.shape==(13824,SLATE,DIM) and q.shape==(100,SLATE,DIM)
    assert x.dtype==q.dtype==np.float16 and np.isfinite(x).all() and np.isfinite(q).all()
    assert np.unique(groups).size==5177==np.unique(np.column_stack([groups,k]),axis=0).shape[0]
    assert np.array_equal(np.bincount(k),np.full(4,3456))
    assert cnt.min()>=1 and cnt.sum()==26487 and (cnt>=5).sum()==692
    assert y.shape==(13824,SLATE) and np.all((y==0)|(y==1))
    assert np.all(y.sum(1)<=cnt)
    return x,q,k,groups,torch.tensor(y,dtype=torch.float32),torch.tensor(cnt,dtype=torch.long)

def tensors(packet,role):
    x,q,k,groups,lbl,total=packet
    give=np.flatnonzero(k!=role)
    hold=np.flatnonzero(k==role)
    assert not np.intersect1d(groups[give],groups[hold]).size
    assert (not len(hold))==(role==4)
    train=torch.as_tensor(x[give],dtype=torch.float32)
    index=np.arange(len(q))if role==4 else hold
    ev=torch.as_tensor(q if role==4 else x[hold],dtype=torch.float32)
    # Each model estimates these moments on complementary development groups only.
    std,mean=torch.std_mean(train,dim=(0,1),unbiased=False)
    std=std.clamp(min=.025)
    for v in (train,ev):
        v.sub_(mean).div_(std).clamp_(-6,6)
    c=plan_y(total[give])
    frequency=torch.bincount(c,minlength=3).float()/len(c)
    assert (frequency>0).all()
    return train,ev,lbl[give],c,frequency,index,mean,std

@torch.no_grad()
def predict(net,ev,freq):
    net.eval()
    totals=[];scores=[]
    for x in ev.split(BATCH):
        logits,h=net(x)
        if h is None:
            scores.append(logits.sigmoid())
        else:
            scores.append(mixture(logits,h,freq))
            totals.append(h.softmax(1))
    return torch.cat(scores),torch.cat(totals) if totals else torch.empty(len(ev),0)

def fit(path,kind,role,seed,data,signature,threads):
    train,ev,lbl,c,freq,index,mu,sd=data
    name=f"{kind}_s{seed}_r{role}"
    location=path/name
    card=location.with_suffix(".json")
    pred=location.with_suffix(".npz")
    model=location.with_suffix(".pt")
    partial=path/"restart"/name
    partial.parent.mkdir(exist_ok=True)
    state=partial.with_suffix(".pt")
    spec=dict(signature=signature,kind=kind,role=role,seed=seed,epochs=EPOCHS,steps=list(STEPS),
        batch=BATCH,train=len(train),apply=len(ev),group_counts=torch.bincount(c).tolist(),
        arch="point"if kind=="point"else "shared-two-head",torch=str(torch.__version__),numpy=np.__version__,
        threads=threads,application_labels=False)
    if card.exists():
        prev=json.loads(card.read_bytes())
        assert prev["fit"]==spec and sha(model)==prev["model"] and sha(pred)==prev["predictions"]
        log("reused",name)
        return
    start=time.time()
    torch.manual_seed(seed+97*role)
    net=Network(kind)
    optim=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.025)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,EPOCHS,eta_min=.00010)
    stream=torch.Generator().manual_seed(seed+role)
    bank=[]
    losses=[]
    first=0
    if state.exists():
        prev=restore(state)
        assert prev["fit"]==spec
        net.load_state_dict(prev["network"])
        optim.load_state_dict(prev["optimizer"])
        schedule.load_state_dict(prev["scheduler"])
        stream.set_state(prev["sampler"])
        torch.set_rng_state(prev["rng"])
        bank=prev["bank"]
        losses=prev["losses"]
        first=prev["epoch"]
        assert first==len(losses)
        log("resumed",name,first)
        del prev
    for epoch in range(first,EPOCHS):
        value=0.
        net.train()
        for selected in torch.randperm(len(train),generator=stream).split(BATCH):
            x=train.index_select(0,selected)
            output=net(x)
            risk=objective(output,lbl[selected],c[selected])
            optim.zero_grad(set_to_none=True)
            risk.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.5)
            optim.step()
            value+=risk.item()*len(selected)
        schedule.step()
        losses.append(value/len(train))
        assert math.isfinite(losses[-1])
        e=epoch+1
        if e in STEPS:
            bank.append({k:t.detach().clone()for k,t in net.state_dict().items()})
        if e%5==0:
            save(state,dict(fit=spec,epoch=e,network=net.state_dict(),optimizer=optim.state_dict(),
                    scheduler=schedule.state_dict(),sampler=stream.get_state(),rng=torch.get_rng_state(),
                    losses=losses,bank=bank))
            log("epoch",name,e,round(losses[-1],5),round(time.time()-start,2))
    assert len(bank)==len(STEPS)and len(losses)==EPOCHS
    save(model,dict(networks=bank,mean=mu,scale=sd,frequency=freq,settings=spec))
    trained=restore(model)
    forecasts=[];posterior=[]
    for params in trained["networks"]:
        net.load_state_dict(params,strict=True)
        scores,mix=predict(net,ev,freq)
        assert torch.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1
        assert torch.isfinite(mix).all()
        forecasts.append(scores);posterior.append(mix)
    result=torch.stack(forecasts).mean(0).numpy()
    probs=torch.stack(posterior).mean(0).numpy()
    assert result.shape==(len(index),SLATE,4 if kind=="breadth"else 1)
    save(pred,dict(score=result,regime=probs,index=index.astype("i4")))
    seconds=time.time()-start
    save(card,dict(fit=spec,model=sha(model),predictions=sha(pred),seconds=seconds,
        train_losses=losses,parameters=sum(p.numel()for p in net.parameters()),
        columns=list(METHODS if kind=="breadth"else METHODS[:1])))
    log("SAVED",name,round(seconds,2),result.shape)

def audit(opts):
    assert sha(opts.data)==opts.digest
    signature=dict(packet=opts.digest,program=sha(Path(__file__)))
    records={}
    total=0
    for kind in ARCH:
        for seed in SEEDS:
            for role in ROLES:
                root=opts.out/f"{kind}_s{seed}_r{role}"
                card=root.with_suffix(".json")
                entry=json.loads(card.read_bytes())
                fit=entry["fit"]
                assert fit["signature"]==signature and fit["role"]==role and fit["seed"]==seed
                assert fit["kind"]==kind and fit["steps"]==list(STEPS) and not fit["application_labels"]
                assert len(entry["train_losses"])==EPOCHS
                ckpt=root.with_suffix(".pt")
                assert sha(ckpt)==entry["model"]
                pred=root.with_suffix(".npz")
                assert sha(pred)==entry["predictions"]
                with np.load(pred,allow_pickle=False)as z:
                    n=100 if role==4 else 3456
                    assert z["score"].shape==(n,SLATE,4 if kind=="breadth"else 1)
                    assert np.isfinite(z["score"]).all()
                    assert z["regime"].shape==(n,3 if kind=="breadth"else 0)
                    if kind=="breadth":
                        np.testing.assert_allclose(z["regime"].sum(1),np.ones(n),atol=1.e-6)
                total+=ckpt.stat().st_size
                records[card.name]=dict(card=sha(card),archive=entry["model"],
                        prediction=entry["predictions"],model_bytes=ckpt.stat().st_size)
    report=opts.out/"audit.json"
    status=dict(signature=signature,learners=len(records),checkpoint_bytes=total,receipts=records)
    if report.exists():
        assert json.loads(report.read_bytes())==status
    else:
        save(report,status)
    log("AUDITED",len(records),total,sha(report))

def run(opts):
    assert 1<=opts.threads<=8
    torch.set_num_threads(opts.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prove()
    if opts.prove:
        return
    assert opts.data is not None and opts.digest and opts.out is not None
    if opts.audit:
        audit(opts)
        return
    assert set(opts.roles)<=set(ROLES) and set(opts.kinds)<=set(ARCH) and set(opts.seeds)<=set(SEEDS)
    packet=read_packet(opts.data,opts.digest)
    spec=dict(packet=opts.digest,program=sha(Path(__file__)))
    opts.out.mkdir(parents=True,exist_ok=True)
    for role in opts.roles:
        data=tensors(packet,role)
        for seed in opts.seeds:
            for kind in opts.kinds:
                fit(opts.out,kind,role,seed,data,spec,opts.threads)
        del data
    log("COMPLETE",opts.roles,opts.kinds,opts.seeds)

if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--prove",action="store_true")
    cli.add_argument("--audit",action="store_true")
    cli.add_argument("--data",type=Path)
    cli.add_argument("--digest")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--roles",type=int,nargs="+",default=ROLES)
    cli.add_argument("--kinds",nargs="+",default=ARCH)
    cli.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    cli.add_argument("--threads",type=int,default=2)
    run(cli.parse_args())
