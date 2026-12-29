"""Endpoint sharing, with common receptor embeddings and a context gate."""
from pathlib import Path
import os,sys,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from types import SimpleNamespace as Box
from latent_issue22 import prepare,AXES,REQUESTS,BASE,TEMP,THREADS,log,note,save,load,sha,signed
import classifier22 as h
import latent22 as bank
from opposed22 import encode,T
PLAN=Path(__file__).with_name('CROSSASSAY.md')
ARMS=('utility','bilinear','cycle','shuffled','sign','cold')
SEEDS=(7117,520861,874163)
STORE=h.STORE
PRIMARY='cycle__adjusted'
def locations(a,history):
    # Freeze three existing encoders. The conditional models below receive
    # no request labels, masks or other measurements from these six screens.
    indices=np.r_[history.drugs,h.N+np.arange(h.Q)]
    x=torch.as_tensor(a.x[indices],device='cpu')
    shift=torch.arange(8,dtype=torch.uint8,device='cpu')
    r=signed(BASE/'check4B/issued.json',bank.PINS)
    field=[];inputs={}
    for key in ('p3_1','relative_1','select_2'):
        root=STORE/'class4A'/key
        proof=signed(root/'issued.json',r['inputs'][key])
        assert proof['training_only']and not proof['test_outcomes']and proof['final']==sha(root/'final.pt')
        rec=torch.load(root/'final.pt',map_location='cpu',weights_only=True)
        kind,_,epoch=h.RUNS[key]
        assert rec['epoch']==epoch and rec['cfg']==proof['cfg']
        net=h.Classifier(kind);net.load_state_dict(rec['model']);net.cpu().eval()
        with torch.no_grad():out=torch.cat([net.hidden(h.decode(v,shift))for v in x.split(2048)])
        t=out[:-h.Q]
        field.append(((out-t.mean(0))/t.std(0).clamp_min(.03)).clamp(-7.,7.))
        inputs[key]=proof['final']
    return torch.cat(field,1),inputs
def pack(a,d):
    pos=d.diff>0;neg=d.diff<0
    active=np.flatnonzero(pos|neg)
    counts=np.bincount(d.pair,minlength=2*T*T)
    cells=np.flatnonzero((np.bincount(d.pair[pos],minlength=2*T*T)>0)&(np.bincount(d.pair[neg],minlength=2*T*T)>0))
    def tensor(x):return torch.as_tensor(x,device='cpu')
    def pool(flag):
        idx=np.flatnonzero(flag)
        key=d.pair[idx]
        assert (np.diff(key)>=0).all()
        n=np.bincount(key,minlength=2*T*T)
        return tensor(idx),tensor(np.cumsum(n)-n),tensor(n)
    # Pair-specific sign shuffling, including each tie, preserves exact label counts.
    ix=d.moved
    return Box(at=tensor(np.stack((d.ids,d.pair//T%T,d.pair%T,d.pair//(T*T)),axis=1).astype('i8')),
               sign=tensor(d.diff),strength=tensor(d.graded),active=tensor(active),shift=tensor(ix.astype('i8')),
               left=pool(pos),right=pool(neg),cells=tensor(cells),counts=tensor(counts))
def draw(x,g):
    i,start,n=x
    return i[start[g]+(torch.rand(len(g),device='cpu')*n[g]).long()]
class Compass(nn.Module):
    """Shared endpoint-specific receptor modulation and a compound-dependent
    difference-of-utilities head. An optional antisymmetric interaction
    relaxes transitivity without ever favouring a receptor address order.
    """
    def __init__(self,interact,width=96):
        super().__init__()
        self.interact=interact
        self.ligand=nn.Sequential(nn.Linear(1500,288),nn.LayerNorm(288),nn.GELU(),
                   nn.Dropout(.22),nn.Linear(288,width),nn.LayerNorm(width))
        self.receptor=nn.Embedding(T,width)
        self.scale=nn.Embedding(2*T,width)
        self.context=nn.Embedding(2,width)
        self.bias=nn.Embedding(2*T,1)
        self.intercept=nn.Embedding(T,1)
        self.common=nn.Sequential(nn.Linear(width,80),nn.GELU(),nn.Linear(80,1))
        self.cross=nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,1,bias=False))
        self.shift=nn.Sequential(nn.Linear(width,width,bias=False),nn.Tanh())
        nn.init.zeros_(self.bias.weight);nn.init.zeros_(self.intercept.weight)
    def pair(self,q,j,k,e):
        l=j+e*T;r=k+e*T
        a=self.receptor(j)+.42*self.scale(l)
        b=self.receptor(k)+.42*self.scale(r)
        x=q*(1.+.25*torch.tanh(self.context(e)))
        mixed=self.common(x*a)-self.common(x*b)
        diff=(x*(a-b)).sum(1,keepdim=True)/13.+mixed
        if self.interact:
            # Antisymmetric gating depends on both receptors.
            gate=1.+.6*self.shift(a+b)
            z=x*(a-b)*gate
            diff=diff+.45*(self.cross(z)-self.cross(-z))
        bias=.60*(self.bias(l)-self.bias(r))+(self.intercept(j)-self.intercept(k))
        return (diff+bias).flatten(),diff.flatten()
    def forward(self,field,z):
        i,j,k,e=z.T
        return self.pair(self.ligand(field[i]),j,k,e)
@torch.no_grad()
def predict(net,features,addr):
    net.eval()
    i,j,k,e=[torch.as_tensor(x,device='cpu')for x in addr]
    x=net.ligand(features[-h.Q:])
    m,l=net.pair(x[i],j,k,e)
    v,w=net.pair(x[i],k,j,e)
    assert torch.isfinite(m).all()and torch.isfinite(l).all()
    assert torch.max(abs(v+m))<1.e-4 and torch.max(abs(w+l))<1.e-4
    return torch.stack([m,l]).cpu().numpy()
def fit(output,d,features,addr,arm,seed,config):
    root=STORE/output
    key=arm+'_'+str(seed);done=root/(key+'.json')
    cfg=dict(**config,arm=arm,seed=seed)
    if done.exists():
        rec=signed(done,sha(done));assert rec['cfg']==cfg and sha(root/(key+'.pt'))==rec['checkpoint']
        return load(BASE/output/(key+'.npz'),rec['scores'])['x'],sha(done)
    torch.manual_seed(seed)
    net=Compass(arm!='utility').cpu()
    opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.028,foreach=True)
    field=features
    if arm=='cold':
        # Remove the single-source positive classifier from the fitted input.
        field=features.clone();field[:,:500]=0.
    losslog=[];snap=[]
    steps=1500
    for step in range(steps):
        g=d.cells[torch.randint(len(d.cells),(64,),device='cpu')]
        left=draw(d.left,g);right=draw(d.right,g)
        ids=torch.cat([d.active[torch.randint(len(d.active),(192,),device='cpu')],
                       torch.randint(len(d.sign),(192,),device='cpu'),left,right])
        data=d.at[ids]
        if arm=='shuffled':
            data=data.clone()
            data[:,0]=d.at[d.shift[ids],0]
        observed=d.sign[ids];graded=d.strength[ids]
        m,l=net(field,data)
        a=F.softplus(-observed*m)*observed.abs()
        choice=a.sum()/observed.abs().sum().clamp_min(1)
        order=F.smooth_l1_loss(torch.tanh(m*.5),graded,beta=.40)
        gap=l[-128:-64]-l[-64:]
        reversal=F.softplus(-.75*gap).mean()
        extra=0. if arm in ('utility','bilinear','sign')else 1.
        cost=choice+(.0 if arm=='sign'else .80)*order+extra*.68*reversal
        for v in opt.param_groups:v['lr']=.00013+.0017*(1.-step/steps)**.75
        opt.zero_grad(set_to_none=True)
        cost.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if step+1 in (300,750,steps):
            losslog.append([step+1,choice.item(),order.item(),reversal.item()])
            snap.append(predict(net,field,addr));net.train()
    assert np.isfinite(losslog).all()
    data=np.stack(snap)
    root.mkdir(exist_ok=True,parents=True)
    p=root/(key+'.pt');tmp=p.with_suffix('.part')
    torch.save(dict(model=net.state_dict(),cfg=cfg),tmp);tmp.replace(p)
    stamp=save(BASE/output/(key+'.npz'),x=data)
    sign=note(done,dict(cfg=cfg,loss=losslog,scores=stamp,checkpoint=sha(p),held_used=False))
    log('FIT',key,sign,losslog[-1])
    return data,sign
def run(label,assigned):
    t0=time.monotonic()
    root=BASE/label;temp=TEMP/label
    assert not (root/'issued.json').is_file()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    q,t,idx,prior=prepare()
    data=h.raw()
    np.testing.assert_array_equal(q,data.query)
    rows=encode(data,t)
    assert len(rows.drugs)==63118 and len(rows.diff)==2644833
    f,history=locations(data,rows)
    d=pack(data,rows)
    config=dict(bank=h.BANK,origin=bank.PINS,features=history,plan=sha(PLAN),code=sha(__file__),steps=1500)
    if assigned!='aggregate':
        assert assigned in ARMS
        for seed in SEEDS:fit(label,d,f,idx,assigned,seed,config)
        return
    assert all((STORE/label/(a+'_'+str(k)+'.json')).is_file()for a in ARMS for k in SEEDS)
    fields={'base':prior['ordinary']}
    records={};vs={}
    for arm in ARMS:
        examples=[]
        for seed in SEEDS:
            x,lock=fit(label,d,f,idx,arm,seed,config)
            records[arm+'_'+str(seed)]=lock;examples.append(x)
        a=np.mean(examples,0)
        for j,basename in enumerate(('after300','after750','late')):
            for i,head in enumerate(('full','specific')):
                v=np.tanh(.50*a[j,i])
                fields[arm+'__'+basename+'_'+head]=v
                if j==2:vs[(arm,head)]=v
        v=.55*vs[(arm,'full')]+.45*vs[(arm,'specific')]
        fields[arm+'__adjusted']=prior['ordinary']+.35*v
        for key in ('ordinary','BCP','exposure'):
            for w in (.14,.5,1.2):
                fields[f'{arm}__{key}_{w}']=prior[key]+w*v
        log('PART',arm,time.monotonic()-t0)
    for key in ('full','specific'):
        stack=np.stack([vs[arm,key]for arm in ('cycle','bilinear','sign','cold')])
        centre=stack.mean(0)
        agreement=np.abs(np.sign(stack).mean(0))
        for tag,v in [('average',centre),('consensus',centre*agreement),('specificity',centre/(1.+2.*stack.std(0)))]:
            for c in ('ordinary','exposure'):
                for w in (.2,.55,1.2):
                    fields[f'{key}__{tag}_{c}_{w}']=prior[c]+w*v
    assert all(np.isfinite(v).all() and len(v)==84842 for v in fields.values())
    original=signed(BASE/'oPairA/issued.json','3f7adc4b983fb79983bf85181660036ecfec9b44a744ce7a9137cb75dbc39895')
    assert not original['labels'] and original['requests']==REQUESTS
    packet=load(BASE/'oPairA/support.npz',original['support'])
    support=save(root/'support.npz',**packet)
    hashes=save(temp/'issued.npz',names=np.array(list(fields)),score=np.stack(list(fields.values())))
    final=note(root/'issued.json',dict(fields=len(fields),inputs=history,forecasts=hashes,labels=False,
         code=sha(__file__),network=h.BANK,requests=REQUESTS,axes=AXES,plan=sha(PLAN),models=records,
         rows=len(rows.diff),support=support,donor_count=len(rows.drugs)))
    log('SEALED',final,len(fields),time.monotonic()-t0)
if __name__=='__main__':
    assert __debug__
    if len(sys.argv)==3:
        run(sys.argv[1],sys.argv[2])
    else:
        from concurrent.futures import ThreadPoolExecutor
        import subprocess
        def branch(k):
            env=dict(os.environ,OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
            subprocess.run([sys.executable,'-B','-u',__file__,sys.argv[1],k],check=True,env=env)
        with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(branch,ARMS))
        run(sys.argv[1],'aggregate')
        import compass_read22 as grader
        grader.readout(sys.argv[1],sha(__file__))
