"""Assay reconstruction and masked response training for approved kinase studies.

The conditional task is a training-only regulariser. The forward pass used
at application receives neither a target mask nor revealed assay results.
"""
from pathlib import Path
import numpy as np
import os,json,time,sys
from types import SimpleNamespace as NS
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import softmax
import approved22 as u
from io22 import save,sha,log,note,load,THREADS

FIELDS='b99544d9c079ae17e3137c53b576824dd5d2f303d78bc956d0fd26d4ac53b2d4'
FAST=Path(os.environ['SCR'])/'kinase'
SEEDS=[713204,498533,310297]
ROUTES={
    # molecular channel, protein prior, revealed-response loss, ranking emphasis
    'base':('none','aligned',0.,'full'),
    'reconstruct':('none','aligned',.48,'full'),
    'topology':('matched','aligned',.48,'full'),
    'single':('single','aligned',.48,'full'),
    'scrambled':('permute','aligned',.48,'full'),
    'spatial':('shape','aligned',.48,'full'),
    'residual':('residual','aligned',.48,'full'),
    'redistributed':('redistributed','aligned',.48,'full'),
    'neighbour':('shape','rewired',.48,'full'),
    'contrast':('joint','control',.48,'full'),
    'composite':('joint','aligned',.48,'full'),
    'only_identity':('joint','plain',.48,'full'),
    'no_imputation':('joint','aligned',0.,'full'),
    'potency':('joint','pocket',.72,'response'),
    'admission':('joint','aligned',.25,'hit'),
    'moments':('moments','aligned',.48,'full'),
}
def tensor(a):return torch.from_numpy(np.ascontiguousarray(a,dtype='f'))

def packet(source,key):
    if key=='none':return None,None,None
    d=u.OUTPUT/source
    card=d/'verified.json'
    doc=json.loads(card.read_bytes())
    assert doc['cfg']['source']==FIELDS
    p=d/(key+'.json')
    assert sha(p)==doc['parts'][key]
    h=json.loads(p.read_bytes())
    assert h['exposures']==114796 and h['kind']==key and h['adjudicated']==112847 and h['ambiguous']==1949
    z=load(FAST/source/(key+'.npz'),h['digest'])
    assert z['field'].shape==(947,2,424,24)
    # Compare affinities and inhibition separately. Uniform per-query scaling
    # covers all 424 positions. Empty geometry leaves a zero score field.
    field=z['field'].astype('f')
    idx=[0,1,2,4,5,6,7,8,9,10,11,12,14,15,16,17,18,19,20,21]
    out=field[:,:,:,idx].transpose(0,2,1,3).reshape(947,424,-1)
    out=u.standard(out,.1,6.)
    assert not out[~z['ok']].any()
    return out,z['kernel'],sha(card)

def prepare(source,fold,channel,relation):
    d=u.inputs(fold)
    features,similar,pin=packet(source,channel)
    ref=np.isfinite(d.y)
    val=np.nan_to_num(d.y,nan=0).clip(-10.,110.)*.01
    hit=(val>.65)*ref
    y=np.column_stack([ref,hit,val*ref,(hit-.2*ref)/(1+hit.sum(1,keepdims=True))**.55]).astype('f')
    def assemble(base,ix,permit):
        keys=[base,d.aux[ix]]
        a,b,c,r,h=[d.grams[k][ix]for k in u.VIEWS]
        views=[(.58*a+.42*b,16.),(.42*c+.24*r+.34*h,21.)]
        if features is not None:
            keys.append(features[ix])
            # Training queries see chemically disjoint donor panels. Test
            # queries see only the training side of this same outer fold.
            views.append((similar[np.ix_(ix,d.tr)],10.))
        for x,tau in views:
            weights=softmax(np.where(permit,tau*x,-1.e5),axis=1)
            assert not weights[~permit].any()
            n,p,m,v=np.split(weights@y,4,axis=1)
            obj=np.stack([n,p/(n+.03),m/(n+.03),v/(n+.03)],2)
            keys.append(u.standard(obj,.04,6.))
        z=tensor(np.concatenate(keys,axis=2))
        assert torch.isfinite(z).all()
        return z
    mask=d.inner&(d.group[:,None]!=d.group)&(d.source[:,None]!=d.source)
    assert mask.any(1).all()and not np.intersect1d(d.tr,d.te).size
    xx=assemble(d.x,d.tr,mask)
    vv=assemble(d.v,d.te,np.ones((len(d.te),len(d.tr)),bool))
    _,a,cnt=np.unique(d.group,return_inverse=True,return_counts=True)
    _,b,n=np.unique(d.source,return_inverse=True,return_counts=True)
    mult=cnt[a.ravel()]**(-.43)*n[b.ravel()]**(-.22)
    graph=u.graph(d.reg,relation)
    np.fill_diagonal(graph,-100.)
    prior=softmax(graph*13.,axis=1)
    if relation=='plain':prior[:]=0.
    assert not np.diag(prior).any()
    return NS(train=xx,issue=vv,start=tensor(d.anchor),initial=tensor(d.seed),
          truth=tensor(d.y),weight=tensor(mult/mult.mean()),plate=tensor(prior),
          tr=d.tr,te=d.te,signature=pin)

class Profile(nn.Module):
    def __init__(self,width,relation):
        super().__init__()
        self.register_buffer('prior',relation)
        self.embed=nn.Sequential(nn.Linear(width,40),nn.LayerNorm(40),nn.SiLU(),nn.Dropout(.12),
                                 nn.Linear(40,20),nn.SiLU())
        self.affinity=nn.Linear(20,3)
        self.bias=nn.Parameter(torch.zeros(424,3))
        self.identity=nn.Parameter(torch.randn(424,10)*.16)
        self.send=nn.Linear(20,5)
        self.refine=nn.Sequential(nn.Linear(20+3+2*7+3+1,32),nn.LayerNorm(32),nn.SiLU(),
                       nn.Dropout(.08),nn.Linear(32,3))
        self.order=nn.Linear(20,1)
        self.breadth=nn.Sequential(nn.Linear(20,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,x,initial,revealed=None,activity=None):
        n,t,_=x.shape
        state=self.embed(x)
        # Latent receptor correlation is learned across training drugs.
        code=F.normalize(self.identity,dim=1)
        alpha=code@code.T
        alpha=alpha.masked_fill(torch.eye(t,dtype=torch.bool,device=x.device),-100.)
        other=torch.softmax(6.*alpha,1)
        start=self.affinity(state)+self.bias
        anchor=torch.stack([1.12*initial,.92*initial-2.,.18*initial+.22],2)
        logits=anchor+start
        breadth=self.breadth(state.mean(1)).reshape(n)
        if revealed is None:
            hint=x.new_zeros((n,t,3))
        else:
            assert self.training and activity is not None
            hint=torch.stack([revealed.float(),activity*revealed,((activity>.65).float()-.4)*revealed],2)
        base=self.send(state).tanh()
        # Two updates. Receptor self-edges are masked on both paths.
        for _ in range(2):
            probability=logits[:,:,1].sigmoid()
            level=logits[:,:,2].clamp(-.4,1.4)
            if revealed is not None:
                probability=torch.where(revealed,(activity>.65).float(),probability)
                level=torch.where(revealed,activity,level)
            sms=torch.cat((base,probability.unsqueeze(2),level.unsqueeze(2)),2)
            a=self.prior@sms
            b=other@sms
            input_=torch.cat([state,logits,a,b,hint,breadth[:,None,None].expand(-1,t,1)],2)
            logits=anchor+start+self.refine(input_)
        rating=logits[:,:,0]+.45*logits[:,:,1]+1.25*logits[:,:,2]+self.order(state).squeeze(2)
        return rating,logits[:,:,1],logits[:,:,2],breadth

def loss(outputs,truth,valid,weights,kind,step,masked=False):
    rank,logit,dose,breadth=outputs
    count=valid.sum(1).clamp_min(1)
    y=truth.nan_to_num(0.).clamp(-10.,110.)*.01
    a=(truth>65.)&valid
    count_a=a.sum(1)
    keep=count_a>0
    def mean(v,w=weights):return (w*v).sum()/w.sum().clamp_min(.001)
    # Positive coverage is one task. The potency and prevalence terms also
    # retain drugs for which no measured interaction crossed the cut.
    p=F.binary_cross_entropy_with_logits(logit,a.float(),reduction='none')
    binary=mean((p*valid*(1.+3.*a)).sum(1)/count)
    error=F.smooth_l1_loss(dose,y,beta=.16,reduction='none')
    level=mean((error*valid).sum(1)/count)
    if masked:return binary+1.7*level
    mass=torch.log1p(100.*count_a.float()/count)
    calibration=mean(F.smooth_l1_loss(breadth,mass,reduction='none'))
    # Conditional mass of placing active targets early without replacement.
    # A sampled ordering of the measured positives avoids privileging one of
    # several tied positives. Optimise at most the first ten selections.
    temp=.90-.32*step
    z=rank/temp
    j=(torch.rand_like(rank)+a.float()*2.).topk(10,1).indices
    positive=a.gather(1,j)
    take=torch.zeros_like(a).scatter_(1,j,positive)
    other=z.masked_fill(take|~valid,-1.e5).logsumexp(1,keepdim=True)
    selected=z.gather(1,j)
    remaining=selected.masked_fill(~positive,-1.e5).flip(1).logcumsumexp(1).flip(1)
    terms=(torch.logaddexp(remaining,other)-selected)*positive
    list_loss=mean(terms.sum(1)/positive.sum(1).clamp_min(1),weights*keep)
    any_hit=z.masked_fill(~valid,-1.e5).logsumexp(1)-z.masked_fill(~a,-1.e5).logsumexp(1)
    rare=weights*keep*(1.+count_a.float()/4.)**-.42
    best=mean(any_hit,rare)
    if kind=='response':return .45*list_loss+.32*best+.88*binary+2.1*level+.16*calibration
    if kind=='hit':return .23*list_loss+.89*best+.32*binary+.64*level+.07*calibration
    return .57*list_loss+.48*best+.44*binary+1.15*level+.11*calibration

def save_state(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.pending')
    torch.save(data,t);t.replace(p)
    return sha(p)

@torch.no_grad()
def issue(m,z):
    m.eval()
    o={}
    for i in range(0,len(z.te),52):
        g=slice(i,i+52)
        rank,logit,dose,breadth=m(z.issue[g],z.initial[g])
        for k,v in [('rank',rank),('logit',logit),('dose',dose)]:
            assert torch.isfinite(v).all()
            o.setdefault(k,[]).append(v.numpy())
    return {k:np.concatenate(v) for k,v in o.items()}

def fit(z,tag,fold,mode,seed,epochs):
    t=time.monotonic()
    _,_,gain,emphasis=ROUTES[mode]
    path=u.MODEL/tag/mode/fold/str(seed)
    dest=u.OUTPUT/tag/mode/fold
    dest.mkdir(parents=True,exist_ok=True)
    result=dest/f'{seed}.npz'
    card=result.with_suffix('.json')
    cfg=dict(code=sha(__file__),mode=mode,fold=fold,seed=seed,epochs=epochs,
        basis=u.DOSE,screen=u.SCREEN,nested=u.NESTED,support=z.signature)
    if card.exists():
        old=json.loads(card.read_bytes())
        assert old['cfg']==cfg and old['scores']==sha(result)
        assert all(sha(path/k)==v for k,v in old['weights'].items())
        log('RESTORED',fold,mode,seed);return
    torch.manual_seed(seed)
    m=Profile(z.train.shape[2],z.plate)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.05)
    n=len(z.tr);history=[];before=0;models={}
    state=path/'resume.pt'
    if state.exists():
        data=torch.load(state,map_location='cpu',weights_only=True)
        assert data['cfg']==cfg
        before=data['epoch'];m.load_state_dict(data['parameters']);opt.load_state_dict(data['optimizer'])
        history=data['loss'];models=data['files'];torch.random.set_rng_state(data['rng'])
        log('CONTINUE',fold,mode,seed,before)
    checkpoints=[epochs//2,epochs*3//4,epochs]
    for epoch in range(before+1,epochs+1):
        m.train()
        opt.param_groups[0]['lr']=.00016+.0032*np.cos(np.pi*(epoch-1)/(2*epochs))**2
        vs=[]
        for j in torch.randperm(n).split(46):
            opt.zero_grad(set_to_none=True)
            v=z.train[j]
            truth=z.truth[j]
            measured=torch.isfinite(truth)
            outputs=m(v,z.start[j])
            objective=loss(outputs,truth,measured,z.weight[j],emphasis,epoch/epochs)
            # Training-only reconstruction. At application no observations or
            # measured column indicators are available to this path.
            if gain:
                sample=torch.rand_like(truth)
                rate=.14+.47*torch.rand((len(j),1))
                reveal=(sample<rate)&measured
                given=truth.nan_to_num(0.).clamp(-10,110)*.01
                hints=m(F.dropout(v,.32,training=True),z.start[j],reveal,given)
                auxiliary=loss(hints,truth,measured&~reveal,z.weight[j],emphasis,epoch/epochs,True)
                objective=objective+gain*auxiliary
            objective.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),3.,error_if_nonfinite=True)
            opt.step()
            vs.append(float(objective.detach()))
        history.append(float(np.mean(vs)))
        if epoch in checkpoints:
            p=path/f'epoch{epoch}.pt'
            models[p.name]=save_state(p,m.state_dict())
        if epoch%4==0 or epoch in checkpoints:
            save_state(state,dict(epoch=epoch,cfg=cfg,parameters=m.state_dict(),optimizer=opt.state_dict(),
                loss=history,files=models,rng=torch.random.get_rng_state()))
            log('EPOCH',mode,fold,seed,epoch,round(history[-1],4),round(time.monotonic()-t,1))
    frames=[]
    for j in checkpoints:
        p=path/f'epoch{j}.pt'
        assert sha(p)==models[p.name]
        m.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
        frames.append(issue(m,z))
    out={k:np.stack([a[k]for a in frames])for k in frames[0]}
    for k,v in issue(m,z).items():np.testing.assert_array_equal(v,out[k][-1])
    sig=save(result,idx=z.te,**out)
    log('DONE',mode,fold,seed,note(card,dict(cfg=cfg,weights=models,scores=sig,train=len(z.tr),
          width=z.train.shape[-1],test=len(z.te),checkpoint=sha(state),application_labels=False,
          loss=history,elapsed=round(time.monotonic()-t,2),library=torch.__version__)))

def main(source,tag,arms,n=3,epochs=24):
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    slot=int(os.environ.get('SLOT','1'))-1
    fold=u.b.FOLDS[slot%4]
    mode=arms.split(',')[slot//4]
    channel,relation,_,_=ROUTES[mode]
    z=prepare(source,fold,channel,relation)
    log('DATA',mode,fold,z.train.shape,z.issue.shape)
    for seed in SEEDS[:int(n)]:fit(z,tag,fold,mode,seed,int(epochs))
if __name__=='__main__':main(*sys.argv[1:])
