"""Paired historical SAR. Learn conditional preference without synthetic weak labels."""
from themes22 import *
from exposure22 import episodes
from proof22 import dated
import vault as v
from ruling22 import material
def t(x,dtype=None):return torch.as_tensor(x,device='cuda',dtype=dtype)
def source():
    hist=dated()
    z=v.read(v.check(v.EARLY/'completion/episodes.npz',v.EPISODES),'donor','fold','train','representative','eligible')
    z['safe']=~episodes()['disjoint']
    p=v.check(v.ROOT/'phase16_2026-12-20/core/molecular/packed.npy',LIGAND)
    pack=np.load(p,mmap_mode='r')
    u=v.read(v.check(v.EARLY/'series/series_wide.npz',FILTER),'broad_index')
    addr=u['broad_index'][hist.representative]
    m=v.read(v.check(v.EARLY/'direction/direction18.npz',PROFILE),'fp','protein','eligible')
    v.eq(m['fp'],v.read(v.check(v.DEV,v.PACK),'packed')['packed'])
    z['compact']=np.searchsorted(z['eligible'],hist.target)
    v.eq(z['eligible'][z['compact']],hist.target)
    return NS(**z,x=hist,reference=pack,addr=addr,fp=m['fp'],protein=m['protein'][z['eligible']].astype('f'))
def panel(d,omit=None,validate=False):
    y=d.x;i=y.i
    keep=d.safe[i]
    if validate:
        assert omit is not None
        keep=keep&d.train&(d.fold[i]==omit)
    elif omit is not None:
        keep=keep&d.donor[omit,i]
    ni=len(d.safe)
    active=np.flatnonzero(keep&(y.label>0));weak=np.flatnonzero(keep&(y.label<0))
    na=np.bincount(i[active],minlength=ni);nw=np.bincount(i[weak],minlength=ni)
    mixed=np.flatnonzero((na>0)&(nw>0))
    ai=np.searchsorted(i[active],mixed);wi=np.searchsorted(i[weak],mixed)
    total=na[mixed]*nw[mixed];q=np.repeat(np.arange(len(mixed)),total)
    step=np.arange(len(q))-np.repeat(total.cumsum()-total,total)
    a=active[ai[q]+step//nw[mixed][q]];w=weak[wi[q]+step%nw[mixed][q]]
    assert np.array_equal(i[a],i[w])
    left=d.compact[a];right=d.compact[w]
    p=np.bincount(left*S+right,minlength=S*S).reshape(S,S)
    history=np.log((p+1.)/(p.T+1.))
    quantity=(y.doc[a]==y.doc[w])&(y.e[a]==y.e[w])&(y.source[a]==y.source[w])&np.isfinite(y.px[a])&np.isfinite(y.px[w])
    same=(y.doc[a]==y.doc[w])&(y.e[a]==y.e[w])&(y.source[a]==y.source[w])
    strength=np.where(quantity,(y.px[a]-y.px[w]).clip(-1,5),0.)
    info=dict(identities=len(mixed),pairs=len(q),protocol=int(same.sum()),comparable=int(quantity.sum()),
              identity=digest(mixed),records=digest(np.column_stack([a,w])),omit=omit,validation=validate)
    return NS(members=mixed,n=len(mixed),info=info,fp=t(d.reference[d.addr[mixed]]),i=t(q,torch.long),
          a=t(left,torch.long),w=t(right,torch.long),protocol=t(same,torch.float),quantity=t(quantity,torch.float),
          potency=t(strength,torch.float),history=t(history,torch.float),count=t(total,torch.long),
          ptr=t(total.cumsum()-total,torch.long),support=p.sum(0)+p.sum(1),left=a,right=w)
class Response(nn.Module):
    def __init__(self,width=512,depth=3,size=192,rate=.28,no_id=False):
        super().__init__()
        self.dropout=rate
        self.no_id=no_id
        self.start=nn.Linear(5*2048,width,bias=False)
        self.body=nn.Sequential(nn.LayerNorm(width),nn.SiLU(),*(Cell(width,rate)for _ in range(depth)),
            nn.LayerNorm(width),nn.Linear(width,size*2))
        self.id=nn.Parameter(torch.randn(S,size)*.45)
        self.bio=nn.Sequential(nn.Linear(720,384,bias=False),nn.LayerNorm(384),nn.GELU(),
                               nn.Dropout(rate*.5),nn.Linear(384,size,bias=False))
        self.compound=nn.Sequential(nn.Linear(size*3,size*2),nn.GLU(),nn.LayerNorm(size),nn.Dropout(rate))
        self.sign=nn.Linear(size,2)
        self.direction=nn.Sequential(nn.Linear(size*3,size),nn.SiLU(),nn.Dropout(rate),nn.Linear(size,size))
        self.response=nn.Linear(size,1,bias=False)
    def receptors(self,p):
        return F.layer_norm(self.bio(p)+(self.id if not self.no_id else .0),self.id.shape[1:])
    def molecules(self,q):
        x=unpack(q)
        if self.training:
            x=F.dropout(x,.08)*F.dropout(torch.ones_like(x[:,:,:1]),.05)
        return self.body(self.start(x.flatten(1)))
    def outcome(self,z,r):
        a,b=z.chunk(2,-1)
        a,b=torch.broadcast_tensors(a,r)[0],torch.broadcast_tensors(b,r)[0]
        h=self.compound(torch.cat([a,r,b*r],-1))
        return h,self.sign(h)
    def pair(self,z,r,s):
        u,lu=self.outcome(z,r)
        v,lv=self.outcome(z,s)
        context=self.direction(torch.cat([u+v,(u-v).abs(),u*v],-1))
        change=self.response((u-v)*torch.tanh(context)).squeeze(-1)
        direct=lu[...,0]-lv[...,0]
        px=lu[...,1]-lv[...,1]
        return torch.stack([direct+change,direct,px,lu[...,0],lv[...,0]],-1).float()
    def forward(self,x,params,l,r):
        z=self.molecules(x)
        p=self.receptors(params)
        return self.pair(z,p[l],p[r])
def losses(y,b,o,cfg):
    a=b.a[o];w=b.w[o]
    raw=y[:,0];sign=y[:,1];gap=y[:,2]
    empirical=b.history[a,w]
    # Optional prior offset removes some leverage of ubiquitous comparisons.
    lift=raw+cfg.prior*empirical
    ranking=F.softplus(-lift)
    act=F.softplus(-y[:,3])+F.softplus(y[:,4])
    reg=F.smooth_l1_loss(gap,b.potency[o],reduction='none')*b.quantity[o]
    vote=ranking+cfg.sign*act+cfg.potency*reg
    weight=1.+cfg.dose*b.protocol[o]
    return (weight*vote).sum()/weight.sum(),torch.stack([ranking,act,reg,(lift>0).float()]).mean(1)
@torch.no_grad()
def validate(net,protein,b,train,cfg):
    net.eval();pred=[]
    for s in torch.arange(len(b.i),device='cuda').split(4096):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred.append(net(b.fp[b.i[s]],protein,b.a[s],b.w[s]))
    y=torch.cat(pred);prior=train.history[b.a,b.w]
    score=y[:,0]+cfg.prior*prior
    def win(z):return (z>0).float()+.5*(z==0).float()
    def metrics(z):
        ok=win(z)
        single=torch.zeros(b.n,device='cuda').scatter_add_(0,b.i,ok)/b.count
        return [float(ok.mean()),float(single.mean()),float(ok[b.protocol>0].mean()),float(F.softplus(-z).mean())]
    return dict(learned=metrics(score),residual=metrics(y[:,0]),sign=metrics(y[:,1]),prior=metrics(prior))
def matrices():
    x=material();L=v.read(v.check(v.OUT/'controls/margin.npz','1461f5d53af446e10e3164aedd9c92d973111b75cf5a6a30963df820e77edbc1'),'ids')
    q=x.start
    raw=np.column_stack([q['ind'][:v.N],q['joint'][:v.N],x.book['gain'],x.book['sign'],L['ids']])
    raw=np.where(raw<0,raw[:,:1],raw)
    return raw
@torch.no_grad()
def apply(net,protein,d,train):
    net.eval();raw=matrices()
    compact=np.searchsorted(d.eligible,raw)
    v.eq(d.eligible[compact],raw)
    outputs={}
    x=t(d.fp)
    for label,anchor in [('ind',0),('joint',10)]:
        result=[]
        for u in range(0,len(x),128):
            piece=slice(u,u+128);ids=t(compact[piece],torch.long)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                bank=net.receptors(protein);queries=net.molecules(x[piece])
                lhs=bank[ids];rhs=bank[ids[:,anchor:anchor+1]].expand_as(lhs)
                pred=net.pair(queries[:,None],lhs,rhs)
            assert pred.isfinite().all()
            result.append(pred.half().cpu().numpy())
        outputs[label]=np.concatenate(result)
        outputs[label+'_prior']=train.history[t(compact,torch.long),t(compact[:,anchor:anchor+1],torch.long)].half().cpu().numpy()
    return dict(ids=raw,**outputs)
