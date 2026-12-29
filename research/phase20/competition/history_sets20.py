"""GPU episodic classification using relationship graphs *among* signed historical examples."""
from pathlib import Path
from types import SimpleNamespace as NS
import os, sys, time, hashlib, json, gc, math, shutil
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
A=Path(os.environ.get('CP_DATA', Path.home()/'Documents/Ballester-runtime/aigis/phase13_2026-12-18/competition/outputs/cp'))
LOCATION=Path(os.environ['XX_OUT'])/'competition/history_sets'
SIZES={'binding':(12668,6644,13289),'bio':(19238,2748,5497),'protein':(19375,2768,5340),'drug':(19154,2736,5593)}
ARMS=('relation','direct','exposure','reassigned','signs','drug_edges','target_edges')
SEEDS=(140237,286513,731737)
K=64
EPOCHS=26
DEVICE='cuda'
TIC=time.monotonic()
def sha(f):
    with Path(f).open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def sig(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def note(f,v):
    f.parent.mkdir(exist_ok=True,parents=True)
    buf=f.with_suffix('.partial')
    buf.write_text(json.dumps(v,indent=1,sort_keys=True,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    buf.replace(f)
def log(*values):print(round(time.monotonic()-TIC,2),*values,flush=True)
def GPU(x):
    return torch.as_tensor(np.ascontiguousarray(x),device=DEVICE)
def data(tag,reassign):
    f=A/(tag+'.npz');g=A/'grams'/tag
    hashes={f.name:sha(f)}
    train,valid,n=SIZES[tag];total=train+valid+n
    with np.load(f,allow_pickle=False)as a:
        assert train==int(a['tr'])and valid==int(a['nv'])and len(a['y'])==train+valid
        x=a['drug'];u=a['t'];group=np.unique(a['connect'],return_inverse=True)[1].ravel()
        assert len(x)==len(u)==total and np.isin(a['y'],[0,1]).all()
        y=a['y'][:train].astype('f')
    d=GPU(x);p=GPU(u);c=GPU(group[x])
    if tag=='protein':
        assert not np.intersect1d(u[:train],u[-n:]).size
    if tag=='drug':
        assert not np.intersect1d(x[:train],x[-n:]).size
    def read(k):
        f=g/(k+'.npy');v=np.load(f,mmap_mode='r',allow_pickle=False)
        hashes[k]=sha(f)
        a=GPU(v.astype('f'))
        assert torch.isfinite(a).all()and a.shape[0]==a.shape[1]
        return a
    chem=[read('c'+str(i)).clip(0,1)for i in range(5)]
    seq=[read(k)for k in ('seq','domain','local','tetra','lang','bert','sw')]
    scale=seq[-1].diag().clamp_min(1).rsqrt()
    seq[-1]*=scale[:,None];seq[-1]*=scale[None]
    seq[4]=(.5*seq[4]+.5).clip(0,1)
    seq[5]=((seq[5]-.55)/.45).clip(0,1)
    if reassign:
        # Reassign complete identities, consistently for queries and examples.
        # Relations of identical historical target IDs to themselves remain.
        perm=GPU(np.random.default_rng(126499).permutation(len(seq[0])))
        seq=[v[perm[:,None],perm[None,:]]for v in seq]
    ch=.54*chem[0]+.46*sum(chem[1:])/4
    pr=.44*seq[-1]+.23*seq[1]+.145*seq[4]+.085*seq[5]+.10*seq[0]
    pr=pr.clip(0,1)
    bank=torch.empty((total,K,18),device=DEVICE)
    edges=torch.empty((total,2,K,K),device=DEVICE,dtype=torch.float16)
    chosen=np.empty((total,K),'i4')
    labels=GPU(2*y-1)
    same_cold='protein'if tag=='protein'else'drug'if tag=='drug'else'pair'
    def panel(rows):
        sd=d[rows,None];st=p[rows,None]
        diff=c[rows,None]!=c[:train]
        diffp=st!=p[:train]
        allowed=diffp if same_cold=='protein'else diff if same_cold=='drug'else (diff|diffp)
        D=ch[sd,d[:train]]
        Q=pr[st,p[:train]]
        # Continuous scores for the leading analogues. Resolve exact ties by
        # source index, without using the target labels.
        ranks=1.e-7*torch.arange(train,device=DEVICE,dtype=torch.float64)/train
        pick=[]
        for key,m in ((D*Q+.11*(D+Q),32),(D+.20*Q,16),(Q+.2*D,16)):
            raw=key.double()-ranks
            raw.masked_fill_(~allowed,-torch.inf)
            ids=raw.topk(m,1,largest=True,sorted=True).indices
            assert allowed.gather(1,ids).all()
            pick.append(ids)
            allowed.scatter_(1,ids,False)
        ix=torch.cat(pick,1)
        lig=d[ix];rec=p[ix]
        assert ix.max()<train
        if tag=='protein':assert (st!=rec).all()
        elif tag=='drug':assert (c[ix]!=c[rows,None]).all()
        else:assert ((c[ix]!=c[rows,None])|(st!=rec)).all()
        inputs=[a[sd,lig]for a in chem]+[a[st,rec]for a in seq]
        combined=D.gather(1,ix);support=Q.gather(1,ix)
        inputs+=[(sd==lig).float(),(st==rec).float(),combined,support,combined*support,labels[ix]]
        paths=torch.stack([ch[lig[:,:,None],lig[:,None,:]],pr[rec[:,:,None],rec[:,None,:]]],1)
        return torch.stack(inputs,2),paths.half(),ix.int()
    for i in range(0,total,256):
        rows=torch.arange(i,min(total,i+256),device=DEVICE)
        h,e,j=panel(rows)
        bank[rows]=h;edges[rows]=e;chosen[i:i+len(rows)]=j.cpu().numpy()
    test=GPU(np.array([train+1,total-1,1,train+1],dtype='i8'))
    a,b,ids=panel(test)
    assert torch.equal(a,bank[test])and torch.equal(b,edges[test])
    assert torch.isfinite(bank).all()and torch.isfinite(edges).all()
    assert not (np.diff(np.sort(chosen,axis=1),axis=1)==0).any()
    z=NS(bank=bank,edges=edges,y=GPU(y),train=train,total=total,tag=tag)
    z.perm=GPU(np.random.default_rng(9702137).random((total,K)).argsort(1))
    z.meta=dict(tag=tag,files=hashes,scheme=same_cold,reassigned=reassign,neighbours=sig(chosen),
                source=sha(__file__),protocol=sha(HERE/'HISTORY_SETS.md'),seeds=list(SEEDS),
                epochs=EPOCHS,torch=str(torch.__version__),k=K)
    log('READY',tag,reassign,z.meta['neighbours'],round(torch.cuda.max_memory_allocated()/2**20))
    return z

class Episode(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.arm=method
        self.stem=nn.Sequential(nn.Linear(18,64),nn.SiLU(),nn.Linear(64,64),nn.LayerNorm(64))
        self.sign=nn.Linear(64,32)
        self.query=nn.Linear(64,8)
        self.key=nn.Linear(64,8)
        self.modify=nn.Sequential(nn.Linear(64+32+6,96),nn.SiLU(),nn.Dropout(.13),nn.Linear(96,64))
        self.read=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,16))
        self.fuse=nn.Sequential(nn.LayerNorm(144),nn.Linear(144,80),nn.SiLU(),nn.Dropout(.16),
                                nn.Linear(80,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x,edge):
        n=len(x)
        h=self.stem(x)
        # The weights of related analogues are conditioned on the query similarities.
        mol,p=edge.float().unbind(1)
        if self.arm=='drug_edges':p=torch.zeros_like(p)
        if self.arm=='target_edges':mol=torch.zeros_like(mol)
        mask=(1.-torch.eye(K,device=x.device))
        u=torch.stack((mol.square(),p.square(),mol*p),1)*mask
        size=u.sum(-1)
        relation=(u/(.1+size[:,:,:,None])).mean(1)
        if self.arm=='direct':
            size=size*0;relation=relation*0
        message=torch.bmm(relation,self.sign(h))
        degree=torch.log1p(size).transpose(1,2)
        z=x[:,:,-1:]
        evidence=torch.bmm(relation,z)
        side=torch.cat((degree,evidence,z*evidence,evidence.abs()),2)
        h=h+self.modify(torch.cat((h,message,side),-1))
        values=self.read(h)
        attn=(self.query(h).float()-.4*torch.tanh(self.key(h))).softmax(1)
        incoming=torch.bmm(attn.transpose(1,2),values.float()).flatten(1)
        return self.fuse(torch.cat([incoming,values.float().mean(1)],1)).flatten().float()
def eval_rows(model,z,ix):
    x=z.bank[ix]
    if model.arm=='exposure':x[:,:,-1]=0
    if model.arm=='signs':x[:,:,-1]=x[:,:,-1].gather(1,z.perm[ix])
    return model(x,z.edges[ix])
@torch.no_grad()
def issue(model,z):
    model.eval()
    a=torch.arange(z.train,z.total,device=DEVICE)
    values=torch.cat([eval_rows(model,z,j)for j in a.split(384)])
    chk=GPU(np.array([0,1,len(a)-1,0]))
    error=float((eval_rows(model,z,a[chk])-values[chk]).abs().max())
    assert error<.002 and torch.isfinite(values).all()
    return values.cpu().numpy(),error
def train(z,arm,seed,smoke):
    start=time.monotonic()
    dest=LOCATION/z.tag/(arm+'_'+str(seed));mark=dest/'card.json'
    expect=dict(meta=z.meta,seed=seed,arm=arm)
    state=dest/'model.pt';output=dest/'forecast.npy'
    if mark.exists():
        card=json.loads(mark.read_bytes())
        assert card['plan']==expect and card['weights']==sha(state)and card['predictions']==sha(output)
        log('CHECKED',dest.name);return
    torch.manual_seed(seed)
    model=Episode(arm).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.0021,weight_decay=.035,fused=True)
    size=384
    epochs=2 if smoke else EPOCHS
    num=min(1536,z.train)if smoke else z.train
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0021,epochs=epochs,steps_per_epoch=math.ceil(num/size),
            pct_start=.35 if smoke else .18,div_factor=9.,final_div_factor=12.)
    curves=[]
    for epoch in range(epochs):
        model.train();idx=GPU(np.random.default_rng(seed+epoch*607).permutation(z.train)[:num])
        terms=torch.zeros(2,device=DEVICE)
        for rows in idx.split(size):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE,dtype=torch.bfloat16):
                pred=eval_rows(model,z,rows)
                loss=F.binary_cross_entropy_with_logits(pred,z.y[rows])
            loss.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),4.)
            opt.step();sched.step()
            terms+=torch.stack((loss.detach(),norm))
        row=(terms/math.ceil(num/size)).cpu().tolist();assert np.isfinite(row).all()
        curves.append(row)
    pred,drift=issue(model,z)
    if not smoke:
        dest.mkdir(exist_ok=True,parents=True)
        torch.save(model.state_dict(),state)
        other=Episode(arm).to(DEVICE)
        other.load_state_dict(torch.load(state,map_location=DEVICE,weights_only=True))
        newer,_=issue(other,z)
        assert np.array_equal(pred,newer)
        np.save(output,pred,allow_pickle=False)
        note(mark,dict(plan=expect,weights=sha(state),predictions=sha(output),shape=list(pred.shape),
                       train_losses=curves,elapsed=time.monotonic()-start,drift=drift,outcomes=False))
    log('FIT',z.tag,arm,seed,round(curves[-1][0],5),round(time.monotonic()-start,2),drift)
def run(tags):
    mini=tags[0]=='check'
    if mini:tags=tags[1:]
    assert set(tags)<=set(SIZES)and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest');torch.cuda.set_per_process_memory_fraction(.77)
    for tag in tags:
        for swapped in (False,True):
            z=data(tag,swapped)
            for seed in SEEDS[:1 if mini else 3]:
                for arm in ARMS:
                    if swapped==(arm=='reassigned')and(not mini or arm in ('relation','signs','direct','reassigned')):
                        train(z,arm,seed,mini)
            del z
            gc.collect();torch.cuda.empty_cache()
        log('COMPLETED',tag)
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1:])
