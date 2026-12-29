"""Learn protein-specific transfer gates under a sampled receptor choice loss.

Fit only the dated 2017--2019 packets. Report selection, active yield and
conditional measured sign are different tasks on a shared receptor encoder.
Every recipient gets its own ligand-dependent coefficient at inference.
"""
from risk22 import log,sha,receipt,read,TRAIN,HOME,SCR,THREADS,ROOT,OFF,HISTORY
import sys,os,json,time,math
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DESIGN='011c818a4ee3daa7cdd8f1cc6749006f0bc265b4a266f63af5a52b95d9f9b1bd'
BUILDER='2963e8f7628ba7c7fc63c4903bc1184eb193b1f225d80d4427d62eeaca55e287'
SEEDS=[938311,460817,239851]
MODEL=HOME/'models/discovery'
VIEWS={'complete':[0,1,2,3,4,5,6],'rewired':[0,1,2,3,4,5,6],
       'static':[],'early':[0,1,2,3],'sequence':[3,4],'regional':[5,6],
       'control':[0,1,2,3,4,5,7],'conditional':[0,1,2,3,4,5,6],
       'frequency':[0,1,2,3,4,5,6],'native':[0,1,2,3,4,5,6],
       'coverage':[0,1,2,3,4,5,6],'partial':[0,1,2,3,4,5,6]}
H=3;K=8;D=4;STATS=126;BATCH=640

class Model(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        # Use identical receptor covariates and sampling in all matched graph
        # interventions. Only projected donor evidence changes.
        active=torch.zeros(8)
        active[VIEWS[mode]]=1.
        mask=torch.ones(STATS)
        if mode=='early':
            mask[53:77]=0
            for j in range(6):mask[78+8*j+4:78+8*j+8]=0
        if mode=='partial':mask[:]=0.
        self.register_buffer('mask',mask)
        self.register_buffer('active',active)
        self.desc=nn.Sequential(nn.Linear(STATS,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.13),
            nn.Linear(64,48),nn.SiLU(),nn.Linear(48,H*(K*D+1)))
        self.gate=nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,H*D))
        self.scale=nn.Parameter(torch.full((H,K,D),.12))
    def receptor(self,traits):
        y=self.desc(traits*self.mask[None,:]).view(-1,H,K*D+1)
        base=y[:,:,0].clamp(-12.,12.)
        if self.mode=='conditional':base=base*0
        coef=y[:,:,1:].reshape(-1,H,K,D)+self.scale[None,:,:,:]
        # Smooth clipping limits domination by one near-duplicate donor.
        coef=1.8*torch.tanh(coef*.55)*self.active[None,None,:,None]
        if self.mode=='partial':coef=coef*coef.new_tensor([1.,1.,0.,1.])
        return base,coef
    def query(self,c):
        return (1.+.75*torch.tanh(self.gate(c))).view(-1,H,D)
    def forward(self,m,ctx,at,v):
        # m [proteins,126], ctx [queries,9], at [queries,65],
        # v [queries,65,8,4]. Apply the same gate to all sampled proteins.
        b,w=self.receptor(m)
        gate=self.query(ctx)
        y=torch.einsum('bnhkd,bnkd,bhd->bnh',w[at],v,gate)
        return b[at]+y

def tensors(source,kind):
    path=ROOT/source
    p=path/'design.json'
    assert sha(p)==DESIGN
    recipe=json.loads(p.read_bytes())
    assert recipe['source']==HISTORY and recipe['code']==BUILDER and recipe['labels_through']==2019
    answer=[]
    for y,s in TRAIN:
        if s>=0 and kind=='native':continue
        key=f'{y}_{s}'
        f=path/(key+'.json')
        assert sha(f)==recipe['stages'][key]
        c=json.loads(f.read_bytes())
        t=SCR/source/(key+'.npz')
        assert sha(t)==c['digest']
        assert c['year']==y and c['slot']==s
        with np.load(t,allow_pickle=False)as z:
            v=z['swap']if kind=='rewired'else z['message']
            # Pre-sampling used a common negative proposal for every arm.
            active=z['active'].astype('f')
            weak=z['weak'].astype('f')
            power=.32 if kind not in ('frequency','coverage')else (0 if kind=='frequency'else .82)
            wt=(z['exposure'].astype('d')**(-power))*(z['seen']**(-.5))
            wt=(wt/wt.mean()).astype('f')
            assert active.shape==weak.shape==wt.shape and v.shape==(len(wt),OFF+1,K,D)
            assert z['traits'].shape==(c['n'],STATS)
            answer.append(NS(calendar=(y,s),n=len(wt),values=torch.from_numpy(v),
                         query=torch.from_numpy(z['context']),target=torch.from_numpy(z['traits']),
                         ids=torch.from_numpy(z['at'].astype('i8')),logp=torch.from_numpy(z['logp']),
                         sign=torch.from_numpy(active),valid=torch.from_numpy(active+weak),
                         weight=torch.from_numpy(wt)))
    return answer

def objective(scores,z,ii):
    # The positive and iid sampled competitors share the same density
    # correction. Repeated draws are permissible, including the positive id.
    logits=scores[:,:,:2]-z.logp[ii,:,None]
    ce=-F.log_softmax(logits,dim=1)[:,0]
    y=z.sign[ii]
    w=z.weight[ii]
    report=(ce[:,0]*w).mean()
    selected=ce[:,1]*y*w
    activity=selected.sum()/torch.sum(y*w).clamp(min=1.)
    balance=F.binary_cross_entropy_with_logits(scores[:,0,2],y,reduction='none')
    # Only *measured* signs enter this head.
    sign=torch.sum(balance*w*z.valid[ii])/torch.sum(w*z.valid[ii]).clamp(min=1.)
    return .48*report+.52*activity+.68*sign,torch.stack((report,activity,sign)).detach()

def write_state(path,recipe):
    path.parent.mkdir(exist_ok=True,parents=True)
    t=path.with_suffix('.partial')
    torch.save(recipe,t);t.replace(path)
    return sha(path)
def fit(tag,kind,seed,sets,epochs,program):
    t=time.monotonic()
    folder=MODEL/tag/kind
    f=folder/(str(seed)+'.pt');p=f.with_suffix('.json')
    cfg=dict(model=kind,seed=seed,code=program,source=DESIGN,epochs=epochs)
    if p.exists():
        c=json.loads(p.read_bytes())
        assert c['recipe']==cfg and c['weights']==sha(f)
        log('ALREADY COMPLETE',kind,seed)
        return sha(p)
    torch.manual_seed(seed)
    model=Model(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.0024,weight_decay=.04)
    steps=0;stats=[]
    resume=f.with_suffix('.checkpoint')
    start=0
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        assert state['recipe']==cfg
        model.load_state_dict(state['parameters'])
        opt.load_state_dict(state['optimizer'])
        torch.random.set_rng_state(state['cpu_rng'])
        start=state['epoch'];stats=state['stats'];steps=state['steps']
        log('RECOVERY',kind,seed,start)
    for epoch in range(start,epochs):
        rng=np.random.default_rng(seed+1009*epoch)
        plan=[]
        for j,z in enumerate(sets):
            cycles=1 if z.calendar[1]>=0 or kind=='native'else 4
            for _ in range(cycles):
                order=rng.permutation(z.n)
                for ix in np.array_split(order,math.ceil(z.n/BATCH)):
                    plan.append((j,torch.from_numpy(ix)))
        rng.shuffle(plan)
        values=[]
        for b,(j,idx) in enumerate(plan):
            progress=(epoch+b/len(plan))/epochs
            lr=.00015+.0024*(.5+.5*math.cos(math.pi*progress))*min(1.,.15+steps/80)
            opt.param_groups[0]['lr']=lr
            z=sets[j]
            opt.zero_grad(set_to_none=True)
            scores=model(z.target,z.query[idx],z.ids[idx],z.values[idx].float())
            loss,details=objective(scores,z,idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
            opt.step()
            steps+=1
            values.append(details.numpy())
        scores=np.mean(values,axis=0).tolist()
        stats.append([epoch+1,*scores])
        if (epoch+1)%3==0 or epoch+1==epochs:
            write_state(resume,dict(recipe=cfg,parameters=model.state_dict(),optimizer=opt.state_dict(),
              steps=steps,epoch=epoch+1,stats=stats,cpu_rng=torch.random.get_rng_state()))
        log('EPOCH',kind,seed,epoch+1,steps,np.round(scores,5).tolist(),round(time.monotonic()-t,1))
    params=write_state(f,model.state_dict())
    checked=Model(kind)
    checked.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    model.eval();checked.eval()
    with torch.no_grad():
        d=sets[0]
        args=(d.target,d.query[:3],d.ids[:3],d.values[:3].float())
        torch.testing.assert_close(checked(*args),model(*args),rtol=0,atol=0)
        assert torch.isfinite(checked(*args)).all()
    return receipt(p,dict(recipe=cfg,weights=params,steps=steps,stats=stats,
            events=sum(z.n for z in sets),seconds=round(time.monotonic()-t,2),
            snapshot=sha(resume),version=torch.__version__,labels_through=2019))
def run(source,tag,keys,nseeds='3',epochs='18'):
    k=int(os.environ['SLOT'])-1
    kind=keys.split(',')[k]
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    sets=tensors(source,kind)
    log('FIT',kind,THREADS,sum(z.n for z in sets))
    stages={seed:fit(tag,kind,seed,sets,int(epochs),sha(__file__))for seed in SEEDS[:int(nseeds)]}
    log('FINISHED',kind,receipt(ROOT/tag/(kind+'.json'),dict(model=kind,source=DESIGN,stages=stages,
          epochs=int(epochs),code=sha(__file__),builder=sha(Path(__file__).with_name('risk22.py')))))
if __name__=='__main__':run(*sys.argv[1:])
