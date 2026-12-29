"""Train two-way modality attention on strictly disjoint crossed development rectangles.

Inputs are response-free. Coordinates, projection statistics, comparison samples,
reference partners and all fitted parameters use only the retained rectangle.
"""
import sys, time, math, os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import base20 as b
from variance22 import SIGNATURE

ROOT=Path(os.environ["XXII"])
DEVICE="cuda"
DRUG=['drug_fp','drug_raw','drug_graph','drug_graph2','drug_middle','drug_end','properties']
PROT=['prot_local','pair_tr','pair_quad','prot_esm','prot_protbert','seq_0','ph',
      'bio_domain','bio_molecular','bio_pathway','bio_physical','bio_cavity','bio_region','bio_whole']
RAW={'properties','seq_0','ph'}
DIM=160
LAT=64

def it(x):
    return torch.as_tensor(x,dtype=torch.long,device=DEVICE)

def make(v,keys,train,rng,dim):
    ref=it(train)
    piv=it(rng.choice(train,dim,replace=False))
    pack=[];projection={}
    for name in keys:
        x=v[name]
        if name in RAW:
            a=x[ref];sd=a.std(0)
            x=torch.where(sd>1e-5,(x-a.mean(0))/sd.clamp_min(1e-5),0.).clamp(-6,6)
            draws=rng.standard_normal((x.size(1),dim),dtype=np.float32)/math.sqrt(x.size(1))
            x=x@torch.as_tensor(draws,device=DEVICE)
            projection[name]=b.digest(draws)
        else:
            x=x[:,piv]
        a=x[ref];sd=a.std(0)
        x=torch.where(sd>1e-5,(x-a.mean(0))/sd.clamp_min(1e-5),0.).clamp(-5,5)
        pack.append(x)
    block=torch.stack(pack,1).contiguous()
    assert torch.isfinite(block).all()
    return block,dict(columns=piv.tolist(),projection=projection)

class Side(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.w=nn.Parameter(torch.randn(m,DIM,LAT)*DIM**-.5)
        self.token=nn.Parameter(torch.randn(m,LAT)*.08)
        self.norm=nn.LayerNorm(LAT)
        self.net=nn.Sequential(nn.Linear(LAT,LAT),nn.SiLU(),nn.Dropout(.17),nn.Linear(LAT,LAT))
        self.gate=nn.Linear(LAT,1)
        self.out=nn.Sequential(nn.LayerNorm(LAT),nn.Dropout(.20),nn.Linear(LAT,1))
    def forward(self,x):
        z=self.norm(torch.bmm(x.transpose(0,1),self.w).transpose(0,1)+self.token)
        z=z+self.net(z)
        s=self.gate(z)
        if self.training:
            s=s.masked_fill(torch.rand_like(s)<.16,-1.e4)
        mean=(s.softmax(1)*z).sum(1)
        return z,mean,self.out(mean)[:,0]

class Cross(nn.Module):
    def __init__(self):
        super().__init__()
        self.d=Side(len(DRUG));self.t=Side(len(PROT))
        self.q=nn.Linear(LAT,LAT,bias=False);self.k=nn.Linear(LAT,LAT,bias=False)
        self.vd=nn.Linear(LAT,LAT);self.vt=nn.Linear(LAT,LAT)
        self.mix=nn.Sequential(nn.LayerNorm(3*LAT),nn.Linear(3*LAT,96),nn.GELU(),
                               nn.Dropout(.28),nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1))
        self.heads=4
    def heads_of(self,x):
        return x.reshape(x.size(0),x.size(1),self.heads,-1).transpose(1,2)
    def forward(self,d,p):
        a,e,m=self.d(d);b,f,n=self.t(p)
        q=self.heads_of(self.q(a));k=self.heads_of(self.k(b))
        u=self.heads_of(self.vd(a));v=self.heads_of(self.vt(b))
        score=torch.matmul(q,k.transpose(-2,-1))*(LAT//self.heads)**-.5
        l=(u*(score.softmax(-1)@v)).mean(2).flatten(1)
        r=(v*(score.transpose(-2,-1).softmax(-1)@u)).mean(2).flatten(1)
        h=self.mix(torch.cat((l,r,e*f),-1))[:,0]
        return m+n+h,m,n,h

def contrasts(y,g):
    good=[]
    for val in np.unique(g):
        rows=np.flatnonzero(g==val)
        pos=rows[y[rows]>0];neg=rows[y[rows]==0]
        if len(pos) and len(neg):good.append((pos,neg))
    assert good
    return good

def draw(pool,steps,n,rng):
    # Sample groups uniformly, then comparisons uniformly within the group.
    loc=rng.integers(len(pool),size=steps*n)
    out=[]
    for k in [0,1]:
        sz=np.array([len(v[k])for v in pool])
        idx=(sz.cumsum()-sz)[loc]+rng.integers(sz[loc])
        out.append(np.concatenate([v[k]for v in pool])[idx])
    return it(np.stack(out,-1).reshape(steps,n,2))

@torch.no_grad()
def issue(model,x,y,d,t,idx,pivd,pivt):
    model.eval()
    def predict(a,k):
        return torch.cat([torch.stack(model(x[i],y[j]),1)for i,j in zip(a.split(2048),k.split(2048))],0)
    def cross(a,k):
        return predict(a.repeat_interleave(len(k)),k.repeat(len(a)))[:,3].view(len(a),len(k))
    a=d[idx];k=t[idx];f,u,v,h=predict(a,k).T
    drug,di=torch.unique(a,return_inverse=True);tar,ti=torch.unique(k,return_inverse=True)
    overall=cross(pivd,pivt).mean()
    drugmain=cross(drug,pivt).mean(1)[di]
    protmain=cross(pivd,tar).mean(0)[ti]
    cf=h-drugmain-protmain+overall
    components=dict(score=f,drug=u+drugmain-overall,protein=v+protmain,
                    pair=cf,raw=h,plain_d=u,plain_p=v)
    torch.testing.assert_close(f,components['drug']+components['protein']+cf,rtol=1e-5,atol=1e-5)
    return {name:value.cpu().numpy()for name,value in components.items()}

def fit(z,i,j,v,arm,seed,weights,epochs):
    rng=np.random.default_rng(seed)
    ix,tx=map(lambda k:np.unique(z[k][i]),['drug','t'])
    x,dp=make(v,DRUG,ix,rng,DIM)
    y,tp=make(v,PROT,tx,rng,DIM)
    align=np.arange(y.size(0))
    if arm=='reassigned':
        ctrl=np.random.default_rng(seed+1127)
        for subset in [tx,np.setdiff1d(align,tx)]:
            align[subset]=ctrl.permutation(subset)
        y=y[it(align)]
    elif arm=='sequence':
        y[:,7:]=0.
    elif arm=='ligand':
        y.zero_()
    elif arm=='nocavity':
        y[:,11:]=0.
    else:assert arm in ['pointwise','aligned','contrast'],arm
    pivd=it(rng.choice(ix,24,replace=False));pivt=it(rng.choice(tx,24,replace=False))
    target=z['y'][i].astype('f')
    assert set(np.unique(target))=={0.,1.}
    labels=torch.as_tensor(target,device=DEVICE)
    d=it(z['drug']);t=it(z['t']);di=d[it(i)];ti=t[it(i)]
    chunks=math.ceil(len(i)/640);steps=chunks*epochs
    a=draw(contrasts(target,z['drug'][i]),steps,160,rng)
    bidx=draw(contrasts(target,z['t'][i]),steps,160,rng)
    torch.manual_seed(seed)
    model=Cross().to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.055,fused=True)
    fractions={'pointwise':(0.,0.),'contrast':(.85,.6)}
    wd,wt=fractions.get(arm,(.32,.32))
    track=[];result={};snapshot={};step=0
    for ep in range(1,epochs+1):
        model.train()
        losslog=[]
        for k in torch.randperm(len(i),device=DEVICE).tensor_split(chunks):
            packed=torch.cat((k,a[step].flatten(),bidx[step].flatten()))
            out,main_d,main_p,c=model(x[di[packed]],y[ti[packed]])
            prob=F.binary_cross_entropy_with_logits(out[:len(k)],labels[k])
            pair=out[len(k):].view(2,160,2)
            q,w=F.softplus(pair[:,:,1]-pair[:,:,0]).mean(1).unbind(0)
            loss=prob+wd*q+wt*w+.06*c.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.25)
            for g in opt.param_groups:
                g['lr']=.00015+.00165*(1-step/steps)**.65
            opt.step()
            step+=1
            losslog.append(torch.stack((loss.detach(),prob.detach(),q.detach(),w.detach())))
        track.append(torch.stack(losslog).mean(0))
        if ep in {3,7,epochs}:
            f=issue(model,x,y,d,t,it(j),pivd,pivt)
            label='final' if ep==epochs else 'ep'+str(ep)
            result.update({label+'_'+k:v for k,v in f.items()})
            snapshot[label]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert step==steps and all(np.isfinite(v).all()for v in result.values())
    result['trace']=torch.stack(track).cpu().numpy()
    assert np.isfinite(result['trace']).all()
    tmp=weights.with_suffix('.pending')
    torch.save(dict(state=snapshot,seed=seed,arm=arm,drug=dp,protein=tp,mapping=align.tolist(),
                    refdrug=pivd.tolist(),refprot=pivt.tolist(),training=i.tolist()),tmp)
    tmp.replace(weights)
    return result

def run(tag,series,arms,begin,end,step,rep,epochs):
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(2)
    b.log('DEVICE',torch.cuda.get_device_name(),torch.__version__)
    a,stamp=b.views(tag,DRUG+PROT)
    assert stamp==SIGNATURE[tag]
    v={k:torch.as_tensor(np.array(w,dtype='f',copy=True),device=DEVICE)for k,w in a.items()}
    del a
    root=ROOT/'models'/'crossed'/series/tag
    root.mkdir(parents=True,exist_ok=True)
    source=b.sha(Path(__file__))
    for ix in range(begin,end,step):
        sd=b.SEEDS[ix//16];cell=ix%16;seed=int(sd)+10007*cell+105943*rep
        z=b.pack(tag,sd);i,j=b.cut(z['fold'],cell);b.disjoint(z,i,j)
        for arm in arms.split(','):
            path=root/f'{sd}_{cell}_{rep}_{arm}.npz'
            record=path.with_suffix('.json')
            weights=path.with_suffix('.pt')
            cfg=dict(source=source,axis=stamp,allocation=int(sd),cell=cell,arm=arm,rep=rep,seed=seed,
                     epochs=epochs,training=b.digest(i),labels=b.digest(z['y'][i]),held=b.digest(j))
            if record.is_file():
                r=b.get(record)
                assert r['cfg']==cfg and r['predictions']==b.sha(path) and r['model']==b.sha(weights)
                b.log('REUSED',path.name)
                continue
            tic=time.monotonic()
            result=fit(z,i,j,v,arm,seed,weights,epochs)
            b.save(path,i=i,j=j,**result)
            t=time.monotonic()-tic
            b.write(record,dict(cfg=cfg,model=b.sha(weights),predictions=b.sha(path),seconds=t,
                job=os.environ['PBS_JOBID'],release=os.environ['REL'],peak=torch.cuda.max_memory_allocated(),
                held_labels=False,version=torch.__version__,gpu=torch.cuda.get_device_name()))
            b.log('FITTED',path.name,round(t,2),result['trace'][[0,-1],0].round(4).tolist(),weights.stat().st_size)
if __name__=='__main__':
    run(*sys.argv[1:4],*map(int,sys.argv[4:]))
