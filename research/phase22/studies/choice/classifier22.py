"""Positive ECFP4 classification control and matched historical alternatives.

The primary control uses the hidden widths, dropout and optimiser of
the existing PPB3-style recipe. Its input vocabulary and observations
are the approved B/C/P23 subset. This is an independent implementation,
not an official released model. No screen label is available during fitting.
"""
import os,sys,json,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
from io22 import log,note,save,sha,signed,load,HOME
CARD='fe2231583f3e36476491dcb6f83277d981703525f438a988c422550ab53c38a4'
BANK='fea745eb811bf6228c4706eab1d54095961afa506c0dea0bfa2ec1fbf72de3c9'
STORE=HOME/'models/choice'
T=2637;Q=1329;N=658360
STEP=500
RUNS={
  'p3_1':('positive',65132,200),'p3_2':('positive',198772,200),
  'all_1':('all',65132,200),'select_1':('select',65132,130),
  'select_2':('select',198772,130),'relative_1':('relative',65132,130)}
STOPS=[10,25,50,100,130,150,200]
def layer(a,b):
    z=nn.Linear(a,b)
    nn.init.xavier_uniform_(z.weight);nn.init.zeros_(z.bias)
    return z
class Classifier(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.parts=1 if kind in ('positive','all')else 4
        self.hidden=nn.Sequential(layer(4096,1000),nn.ReLU(),nn.Dropout(.2),
                                  layer(1000,500),nn.ReLU(),nn.Dropout(.2))
        self.classify=layer(500,T)
        if self.parts==4:
            self.lanes=nn.Sequential(layer(500,384),nn.SiLU(),nn.Dropout(.18),layer(384,3*T))
    def forward(self,x):
        y=self.hidden(x);p=self.classify(y)
        if self.parts==1:return p[:,None,:]
        return torch.cat([p,self.lanes(y)],dim=-1).reshape(len(x),self.parts,T)
def decode(x,shift):
    return ((x[:,:,None]>>shift)&1).reshape(len(x),-1).float()
def raw():
    root=HOME/'results/choice/axis4A'
    m=signed(root/'approved.json',CARD)
    assert m['bank']==BANK and not m['screen_outcomes'] and m['fold']==N+Q
    a=NS(**load(root/'bank.npz',BANK))
    assert a.x.shape==(N+Q,512) and len(a.positive)==974279 and len(a.eligible)==620607
    pos=np.repeat(np.arange(N),a.count)
    t=a.lane.astype('i8')%T
    np.testing.assert_array_equal(np.unique((pos*T+t)[a.sign==1]),a.positive)
    return a
def arrays(a,mode,device):
    tensor=lambda x:torch.as_tensor(x,device=device)
    x=tensor(a.x)
    shift=torch.arange(8,dtype=torch.uint8,device=device)
    for j in [0,N-1,N,N+Q-1]:
        np.testing.assert_array_equal(decode(x[j:j+1],shift).cpu().numpy()[0],np.unpackbits(a.x[j],bitorder='little'))
    # Decode labels only for the current mini-batch.
    y=np.zeros((N,T),'u1')
    y.ravel()[a.positive]=1
    assert y.sum()==len(a.positive)
    valid=(a.eligible if mode=='positive' else np.arange(N)).astype('i8')
    assert len(valid)==(620607 if mode=='positive'else N)
    f=NS(x=x,y=tensor(np.packbits(y,axis=1,bitorder='little')),which=tensor(valid),shift=shift)
    if mode in ('positive','all'):return f
    # Sparse observations within two measured endpoints. The third lane
    # contains positive-only reports which are retained by the shared head.
    mol=np.repeat(np.arange(N),a.count)
    endpoint=a.lane//T
    target=a.lane.astype('i8')%T
    keep=endpoint<2
    ep=endpoint[keep].astype('i8');m=mol[keep];j=target[keep]
    assert (np.diff(m)>=0).all()
    dis=(a.sign[keep]>0).astype('f')
    z=a.deci[keep].astype('f')
    quantitative=z!=-128
    # Preserve quantitative direction while suppressing extreme values.
    level=np.where(quantitative,np.clip(z/12.,-3.,3.),0.)
    assert np.all((2.*dis[quantitative]-1.)*level[quantitative]>=0.)
    bucket=m*2+ep
    group=np.bincount(bucket)[bucket]
    support=np.bincount(bucket,weights=dis)[bucket]
    mixed=(support>0)&(support<group)
    # Form one training contrast for each positive against up to four weak
    # measurements in the same compound and endpoint. It can span sources.
    rng=np.random.default_rng(238631)
    start=np.r_[0,1+np.flatnonzero(np.diff(bucket)),len(bucket)]
    pairs=[]
    for i,k in zip(start[:-1],start[1:]):
        if not mixed[i]:continue
        yes=np.flatnonzero(dis[i:k]>0)+i;no=np.flatnonzero(dis[i:k]==0)+i
        for pick in yes:
            for other in rng.choice(no,size=min(4,len(no)),replace=False):
                pairs.append([m[pick],ep[pick],j[pick],j[other]])
    pairs=np.asarray(pairs,dtype='i8')
    assert len(pairs)>20000 and (pairs[:,2]!=pairs[:,3]).all()
    f.pairs=tensor(pairs)
    # A separate sampled measured likelihood avoids padding each molecule
    # out to the most heavily screened drug in the reference bank.
    f.sign=tensor(dis);f.value=tensor(level);f.exact=tensor(quantitative.astype('f'))
    f.choices=tensor(np.column_stack([m,ep,j]))
    return f

def cost(net,db,mode,ids,steps):
    base=decode(db.x[ids],db.shift)
    if mode in ('positive','all'):
        logits=net(base)[:,0]
        return F.binary_cross_entropy_with_logits(logits,decode(db.y[ids],db.shift)[:,:T])
    other,dual=steps
    n=len(base);u=len(other)
    samples=db.choices[other]
    pairs=db.pairs[dual]
    more=torch.cat([samples[:,0],pairs[:,0]])
    y=net(torch.cat([base,decode(db.x[more],db.shift)]))
    ref=F.binary_cross_entropy_with_logits(y[:n,0],decode(db.y[ids],db.shift)[:,:T])
    idx=torch.arange(u,device=ids.device)+n
    bit=y[idx,1+samples[:,1],samples[:,2]]
    dev=y[idx,3,samples[:,2]]
    signed=F.binary_cross_entropy_with_logits(bit,db.sign[other])
    relative=F.smooth_l1_loss(.55*bit+.45*dev,db.value[other],reduction='none')
    quantitative=(relative*db.exact[other]).sum()/db.exact[other].sum().clamp_min(1.)
    z=torch.arange(len(dual),device=ids.device)+n+u
    def margin(k):
        return .35*y[z,0,k]+y[z,1+pairs[:,1],k]+.4*y[z,3,k]
    contrast=F.softplus(margin(pairs[:,3])-margin(pairs[:,2])).mean()
    w=.19 if mode=='select'else .95
    return 200.*ref+signed+.55*quantitative+w*contrast

def checkpoint(path,payload):
    tmp=path.with_suffix('.pending')
    with tmp.open('wb')as f:torch.save(payload,f)
    tmp.replace(path)
    return sha(path)
@torch.no_grad()
def predict(net,db):
    net.eval()
    x=db.x[N:]
    scores=torch.cat([net(decode(k,db.shift)).cpu()for k in x.split(256)])
    assert scores.shape==(Q,net.parts,T) and torch.isfinite(scores).all()
    return scores.numpy()

def run(label,key):
    mode,seed,epochs=RUNS[key]
    assert torch.cuda.is_available()
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    device='cuda'
    home=STORE/label/key
    home.mkdir(exist_ok=True,parents=True)
    cfg=dict(seed=seed,key=key,mode=mode,source=sha(__file__),data=CARD,epochs=epochs,
             step=STEP,axis=T,droprate=.2,hidden=[1000,500])
    complete=home/'issued.json'
    if complete.exists():
        doc=json.loads(complete.read_bytes())
        assert doc['cfg']==cfg and sha(home/'final.pt')==doc['final']
        for name,s in doc['points'].items():assert sha(home/name)==s
        log('CHECKED',key,sha(complete));return
    a=raw()
    train=arrays(a,mode,device)
    net=Classifier(mode).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=.001,eps=1.e-7,betas=(.9,.999),fused=True)
    log('FIT',key,len(train.which),net.parts,torch.cuda.get_device_name())
    cont=home/'latest.pt'
    start=0;history=[];points={}
    if cont.exists():
        obj=torch.load(cont,map_location=device,weights_only=True)
        assert obj['cfg']==cfg
        start=obj['epoch']
        net.load_state_dict(obj['model'])
        opt.load_state_dict(obj['optimizer'])
        torch.cuda.set_rng_state(obj['rng'].cpu())
        history=obj['history'];points=obj['points']
        for name,h in points.items():assert sha(home/name)==h
        del obj
    for ep in range(start,epochs):
        torch.cuda.synchronize()
        t0=time.monotonic()
        net.train()
        use=train.which[torch.randperm(len(train.which),device=device)]
        cumulative=torch.zeros((),device=device)
        for ids in use.split(STEP):
            opt.zero_grad(set_to_none=True)
            more=None
            if net.parts>1:
                more=(torch.randint(len(train.choices),(320,),device=device),torch.randint(len(train.pairs),(160,),device=device))
            loss=cost(net,train,mode,ids,more)
            loss.backward()
            opt.step()
            cumulative+=len(ids)*loss.detach()
        avg=float(cumulative)/len(use)
        assert np.isfinite(avg)
        stop=ep+1
        history.append((stop,avg,round(time.monotonic()-t0,2)))
        log('EPOCH',key,history[-1])
        if stop in STOPS:
            signal=predict(net,train)
            name='epoch'+str(stop)+'.npz'
            points[name]=save(home/name,values=signal,query=a.query)
        if stop==1 or stop%10==0 or stop in STOPS:
            checkpoint(cont,dict(cfg=cfg,epoch=stop,model=net.state_dict(),optimizer=opt.state_dict(),
                      history=history,rng=torch.cuda.get_rng_state(),points=points))
    assert len(history)==epochs and f'epoch{epochs}.npz'in points
    final=checkpoint(home/'final.pt',dict(cfg=cfg,model=net.state_dict(),epoch=epochs))
    test=Classifier(mode).to(device)
    test.load_state_dict(torch.load(home/'final.pt',map_location=device,weights_only=True)['model'])
    latest=load(home/f'epoch{epochs}.npz',points[f'epoch{epochs}.npz'])
    np.testing.assert_array_equal(latest['values'],predict(test,train))
    np.testing.assert_array_equal(latest['query'],a.query)
    record=dict(cfg=cfg,points=points,final=final,restart=sha(cont),examples=len(train.which),
         training_only=True,history=history,version=str(torch.__version__),gpu=torch.cuda.get_device_name(),
         max_bytes=torch.cuda.max_memory_allocated(),test_outcomes=False)
    log('SEALED',key,note(complete,record))
if __name__=='__main__':run(*sys.argv[1:])
