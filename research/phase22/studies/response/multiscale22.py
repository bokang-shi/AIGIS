"""D-series conditional pharmacology with matched stereochemical and 3D fields.

Everything that determines a model fit comes from the earlier disjoint
historical ledger and response-free molecular channels. The 573 receiving
molecules are evaluated against all 2,607 receptors and four endpoints.
"""
from pathlib import Path
import os,sys,time,json,hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import strong22 as prev
from strong22 import r,gpu,ints,N,RECEIVERS,ROOT,SCORES,BINS,GRID,out
from dose22 import INDEX,MATRIX
TRAIN=323810
TOTAL=TRAIN+RECEIVERS
DICE='87e5625cebab3866be3c9052316189ff63f007bb55e2a4f4f70eea96c2bcd264'
OLD='89b74ab1d8d2c2e9cd646d86d14ab75a2acf82abfecdf53c83978c57dc335db9'
BASIS=Path(os.environ['XXII'])/'results/response'
# shape, receptor, within-receptor, within-ligand, reversal, ordinal
SET={
  'atoms':('atoms','aligned',.38,.51,.40,True),
  'flat':('topology','aligned',.38,.51,.40,True),
  'spatial':('shape','aligned',.38,.51,.40,True),
  'place':('scramble','aligned',.38,.51,.40,True),
  'profile':('shape','absent',.38,.51,.40,True),
  'reshuffle':('shape','reassigned',.38,.51,.40,True),
  'direct':('masked','aligned',.38,.51,.40,True),
  'rank':('shape','aligned',1.42,.12,.22,True),
  'target':('shape','absent',1.42,.12,.22,True),
  'censor':('shape','aligned',.38,.51,.40,False),
  'switch':('shape','aligned',.22,.20,1.62,True),
  'assay':('shape','aligned',.12,1.12,.94,True)}
NB=4096
DUELS=416
CODE=['Ki','Kd','IC50','EC50']

def chemspace(tag):
    f=BASIS/tag/'verified.json'
    info=json.loads(f.read_bytes())
    assert info['cfg']['source']==DICE and info['cfg']['train']==TRAIN and info['cfg']['application']==RECEIVERS
    assert info['cfg']['roster']=='fcd645ef726f9742c2695ca594d573d252c96ce3e8e9bd1be228c54dd074cc14'
    stats={}
    def a(key):
        p=SCORES/tag/(key+'.npy')
        assert r.sha(p)==info['arrays'][key]
        x=np.load(p,allow_pickle=False,mmap_mode='r')
        assert len(x)==TOTAL
        return x
    bits=a('fp')
    valid=ints(np.flatnonzero(a('valid')[:TRAIN]))
    scalar=gpu(np.array(a('scalar'),dtype='f'))
    assert bits.shape==(TOTAL,768)and scalar.shape==(TOTAL,18)
    # The byte representation lives on device. Unpack only observed rows.
    fingerprint=gpu(np.array(bits,copy=True),torch.uint8)
    # Training frequencies centre the hashed chiral descriptors.
    freq=gpu(np.unpackbits(bits[:TRAIN],axis=1,bitorder='little').mean(0,dtype='d'))
    norm=(freq*(1.-freq)).sqrt().clamp_min(.065)
    stats['bits']=dict(offset=freq.cpu(),scale=norm.cpu())
    z=gpu(np.array(a('shape'),dtype='f'))
    reason=ints(np.array(a('reason')))
    valid_shape=(reason==0)|(reason==7)
    topo=valid_shape|((reason>=3)&(reason<=6))
    assert z.shape==(TOTAL,1464)and torch.isfinite(z).all()
    first=z[:,336:672];second=z[:,732:1068]
    second=torch.where((reason==0)[:,None],second,first)
    geo=.5*(first+second)
    permuted=z[:,1128:1464]
    def scaled(x,mask,label):
        take=mask[:TRAIN]
        a=x[:TRAIN][take]
        mu=a.mean(0);sd=a.std(0).clamp_min(.03)
        stats[label]=dict(offset=mu.cpu(),scale=sd.cpu())
        return (((x-mu)/sd).clamp(-6.,6.)*mask[:,None]).half()
    fields={'scalar':scaled(scalar,gpu(np.array(a('valid')),torch.bool),'scalar'),
            'topology':scaled(z[:,:336],topo,'topology'),
            'shape':scaled(geo,valid_shape,'shape'),
            'scramble':scaled(permuted,valid_shape,'scramble')}
    assert len(valid)>.995*TRAIN
    return dict(fingerprint=fingerprint,offset=freq,scale=norm,fields=fields,
                shift=torch.arange(8,device='cuda',dtype=torch.int32),chem_stats=stats,proof=r.sha(f))

def prepare(arm,seed,shared):
    shape,condition,*_=SET[arm]
    alias={'aligned':'ordinal','absent':'ordinalN','reassigned':'ordinalR'}[condition]
    d=prev.data(alias,seed)
    a=r.get_rows(False)
    rows,first=np.unique(a.m*r.T+a.t,return_index=True)
    assert r.sha(Path(prev.__file__))==OLD and len(rows)==N and np.unique(a.m).size==TRAIN
    assert np.array_equal(a.m,a.m[first][d['ix'].cpu().numpy()])
    assert np.array_equal(a.t,a.t[first][d['ix'].cpu().numpy()])
    digest=hashlib.sha256(np.asarray(a.rows,'<i8').tobytes()).hexdigest()
    assert digest=='c604bc9584081b62fed6a859a8c24bc6d72cdff5dfd0b783a424717738ab5995'
    d['m']=ints(a.m[first])
    d['normalization']['chemistry']=shared['chem_stats']
    d['chem']=shared
    d['view']=shape
    return d

def features(q,m,mode):
    with torch.no_grad():
        packed=q['fingerprint'][m]
        x=((packed[:,:,None]>>q['shift'])&1).view(len(m),6144).float()
        x=(x-q['offset'])/q['scale']
        fields=q['fields']
        scalar=fields['scalar'][m].float()
        topology=fields['topology'][m].float()
        shape=fields['scramble'if mode=='scramble'else 'shape'][m].float()
        if mode in ('masked','atoms'):topology.zero_()
        if mode in ('masked','atoms','topology'):shape.zero_()
        if mode=='masked':scalar.zero_();x.zero_()
        return x,torch.cat((scalar,topology,shape),1)

class JointDose(nn.Module):
    def __init__(self,assisted=True,width=192):
        super().__init__()
        def block(n,dim=width,drop=.15):
            return nn.Sequential(nn.Linear(n,dim,bias=False),nn.LayerNorm(dim),nn.SiLU(),nn.Dropout(drop))
        self.assisted=assisted
        self.ec=block(6144)
        self.geom=block(690)
        self.ligand=nn.Sequential(nn.Dropout(.12),block(2*width),nn.Linear(width,width))
        self.rec=nn.Sequential(block(192),nn.Linear(width,width))
        self.fields=nn.Sequential(block(146),nn.Linear(width,width))
        self.code=nn.Embedding(4,width)
        self.context=nn.Sequential(block(4*width),nn.Linear(width,width*2))
        self.gate=nn.Sequential(block(3*width),nn.Linear(width,width))
        self.main=nn.Sequential(block(4*width,width*2),block(width*2),nn.Linear(width,width))
        self.mass=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,BINS+2))
        self.scale=nn.Linear(width,1)
        self.register_buffer('grid',torch.tensor(GRID))
    def encode(self,x,g):
        return self.ligand(torch.cat((self.ec(x),self.geom(g)),1))
    def forward(self,chem,bio,mol,e):
        h=self.fields(chem)
        r=self.rec(bio)
        if not self.assisted:r=torch.zeros_like(r)
        c=self.code(e)
        alpha,beta=self.context(torch.cat((h,r,c,h*c),1)).chunk(2,1)
        w=self.gate(torch.cat((r,c,h),1)).sigmoid()
        state=h+.8*w*(mol*(1+alpha.tanh())+beta)
        combine=self.main(torch.cat((state,r*mol,mol*h,c+mol),1))
        a=self.mass(state+combine).float()
        dist=a[:,:BINS].log_softmax(1)
        boundary=torch.logsumexp(dist[:,14:],1)-torch.logsumexp(dist[:,:11],1)
        margin=.53*boundary+.47*a[:,BINS]
        mean=(dist.exp()*self.grid).sum(1)
        # Independent ligand propensity and receptor-specific residual.
        tendency=a[:,BINS+1]+.35*self.scale(mol).flatten()
        return dist,margin,mean,tendency

def sample(block):
    ix,e,n,start=block
    ids=torch.randint(len(n),(DUELS,),device='cuda')
    j=start[ids]+(torch.rand(DUELS,device='cuda')*n[ids]).long()
    return ix[j].flatten(),e[j].repeat_interleave(ix.shape[1])

def costs(t,score,mu,head,d,ix,config):
    _,_,protein,ligand,reverse,ordinal=config
    n=len(ix);y=d['sign'][ix];w=d['w'][ix]
    active=(y!=0)*w
    unary=F.softplus(-y*score[:n])
    signs=(unary*active).sum()/active.sum().clamp_min(1.)
    bounds=d['allowed'][ix]
    loss=-torch.logsumexp(t[:n].masked_fill(~bounds,-torch.inf),1)
    density=(w*loss).sum()/w.sum()
    ordered=(w*prev.ordinal_loss(t[:n],bounds)).sum()/w.sum()
    def order(v,factor):
        items=v[n:].view(-1,2)
        delta=(items[:,0]-items[:,1])*factor
        within_drug,within_protein,two=delta.split([DUELS,DUELS,2*DUELS])
        both=two.view(-1,2)
        # The smooth minimum is high only if both directions are correct.
        low=-torch.logsumexp(-both,1)
        hard=.5*(F.softplus(-low)+F.softplus(-.68*both.sum(1)))
        return torch.stack((F.softplus(-within_drug).mean(),F.softplus(-within_protein).mean(),hard.mean()))
    rank=.39*order(score,.6)+.36*order(mu,1.8)+.25*order(head,.73)
    full=signs+ligand*rank[0]+protein*rank[1]+reverse*rank[2]
    if ordinal:full+=.16*density+1.6*ordered
    else:
        # No numeric or censoring loss for the sign control. Its ordinal
        # margin participates in the same ranking terms under sign supervision.
        full+=0.*density
    return full,torch.cat((torch.stack((signs,density,ordered)),rank)).detach()

def step(model,d,ix,config):
    rows=[d['ix'][ix]];labels=[d['ep'][ix]]
    for group in d['groups']:
        i,e=sample(group)
        rows.append(i);labels.append(e)
    indices=torch.cat(rows);endpoint=torch.cat(labels)
    h=d['h'][d['recipient'][indices]]
    f=features(d['chem'],d['m'][indices],d['view'])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        mol=model.encode(*f)
        pred=model(d['x'][indices],h,mol,endpoint)
    return costs(*pred,d,ix,config)

@torch.no_grad()
def forecast(model,d):
    model.eval()
    q=torch.arange(TRAIN,TOTAL,device='cuda')
    mol=model.encode(*features(d['chem'],q,d['view']))
    output=[]
    for start in range(0,RECEIVERS*r.T,16384):
        end=min(start+16384,RECEIVERS*r.T)
        row=torch.arange(start,end,device='cuda')
        raw=torch.arange(4,device='cuda').repeat(len(row))
        t=row%r.T
        np.testing.assert_array_equal(t.cpu().numpy(),d['recipient'][row+N].cpu().numpy())
        values=[x.repeat_interleave(4,0)for x in (d['x'][N+row],d['h'][t],mol[row//r.T])]
        _,s,u,g=model(*values,raw)
        output.append(torch.stack((.85*s+.15*g,u,g),1).view(-1,4,3).cpu())
    result=torch.cat(output).numpy().reshape(RECEIVERS,r.T,4,3)
    assert np.isfinite(result).all()
    return result

def fit(inputs,tag,arm,seed,epochs,shared):
    start=time.monotonic()
    outdir=ROOT/tag/f'{arm}_{seed}'
    area=SCORES/tag/f'{arm}_{seed}'
    outdir.mkdir(exist_ok=True,parents=True);area.mkdir(exist_ok=True,parents=True)
    cfg=dict(inputs=inputs,arm=arm,seed=seed,epochs=epochs,source=r.sha(Path(__file__)),
       evidence=MATRIX,ledger=INDEX,features=shared['proof'],old=OLD,plan=list(SET[arm]),
       settings='bfloat16 forward float32 probability and inference')
    card=outdir/'issued.json'
    if card.exists():
        c=json.loads(card.read_bytes())
        assert c['cfg']==cfg and not c['held_labels']
        assert all(r.sha(outdir/k)==v for k,v in c['checkpoints'].items())
        assert all(r.sha(area/k)==v for k,v in c['archive'].items())
        print('REUSE',arm,seed,flush=True);return
    torch.manual_seed(seed)
    d=prepare(arm,seed,shared)
    model=JointDose(SET[arm][1]!='absent').cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0011,weight_decay=.045,fused=True)
    size=len(d['ix'])
    steps=(size+NB-1)//NB
    print('TRAIN',arm,seed,d['sizes'],sum(v.numel()for v in model.parameters()),flush=True)
    pointer=outdir/'resume.json'
    checkpoints={};archives={};history=[];first=1
    if pointer.exists():
        u=json.loads(pointer.read_bytes())
        assert u['cfg']==cfg and r.sha(outdir/u['file'])==u['hash']
        checkpoints=u['checkpoints'];archives=u['archive']
        assert all(r.sha(outdir/k)==v for k,v in checkpoints.items())
        assert all(r.sha(area/k)==v for k,v in archives.items())
        state=torch.load(outdir/u['file'],weights_only=True,map_location='cpu')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.cuda.set_rng_state(state['rng'])
        first=state['epoch']+1;history=state['history']
    for epoch in range(first,epochs+1):
        model.train()
        losses=[]
        for j,ix in enumerate(torch.randperm(size,device='cuda').split(NB)):
            progress=((epoch-1)*steps+j)/(epochs*steps)
            lr=(.00010+.0013*(1.-progress)**.72)*min(1.,.30+progress*20.)
            for g in optimizer.param_groups:g['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            loss,parts=step(model,d,ix,SET[arm])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.45)
            optimizer.step()
            losses.append(parts)
        v=torch.stack(losses).mean(0).cpu().numpy()
        assert np.isfinite(v).all()
        history.append(v.tolist())
        print('EPOCH',epoch,v.round(4).tolist(),round(time.monotonic()-start,2),flush=True)
        if epoch in (6,14,epochs):
            scores=forecast(model,d)
            p=area/f'epoch{epoch}.npy';tmp=p.with_suffix('.w')
            with tmp.open('wb')as f:np.save(f,scores,allow_pickle=False)
            tmp.replace(p)
            archives[p.name]=r.sha(p)
            w=outdir/f'epoch{epoch}.pt';tmp=w.with_suffix('.w')
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                       history=history,rng=torch.cuda.get_rng_state(),epoch=epoch,
                       transform=d['normalization']),tmp)
            tmp.replace(w)
            checkpoints[w.name]=r.sha(w)
            out(pointer,dict(cfg=cfg,checkpoints=checkpoints,archive=archives,file=w.name,hash=checkpoints[w.name]))
    out(card,dict(cfg=cfg,program=os.environ['REL'],job=os.environ['PBS_JOBID'],archive=archives,
         checkpoints=checkpoints,order=CODE,shape=[RECEIVERS,r.T,4,3],training=history,
         held_labels=False,seconds=round(time.monotonic()-start,2),peak=torch.cuda.max_memory_allocated(),
         torch_version=torch.__version__,device=torch.cuda.get_device_name()))
    print('ENDPOINTS',arm,seed,r.sha(card),flush=True)

def run(inputs,tag,arms,seeds,epochs):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    shared=chemspace(inputs)
    for seed in map(int,seeds.split(',')):
        for arm in arms.split(','):
            fit(inputs,tag,arm,seed,int(epochs),shared)
            torch.cuda.empty_cache()
if __name__=='__main__':run(*sys.argv[1:])
