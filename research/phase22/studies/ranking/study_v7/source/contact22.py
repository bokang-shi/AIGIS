"""Cross-attentive ligand / receptor token model for the historical bank.

Five molecular views compete for each of four independent protein views.
A learned receptor embedding is present across the matched biological arms.
Only the documented training period supplies active or weak supervision.
"""
from themes22 import *
EXCLUSION='88140a2e7e0c5200e79844989a67206d0bbda5e752d9b5e248cb6131a270c430'
def unrestricted(positions):
    banned=np.zeros(440783,bool)
    banned[np.asarray(positions,'i8')]=True
    if digest(banned)!=EXCLUSION:raise ValueError('wrong identity closure')
    return banned
def corpus(root,fingerprints,positions,device):
    h=history(root/'direction18.npz',root/'series_wide.npz')
    assert digest(h.i.astype('i4'))=='0bcd854565cde715bdf401581a970afc861bbc8ba5dcc949c83212b8804d7375'
    assert digest(h.t.astype('i2'))=='bd2b933b878e3fe2bc8ac251e9d37872b03d70de4a39fcf9bbaa5cb56590024b'
    assert digest((2*h.y.astype('i1')-1).astype('i1'))=='c26deb7a19863d9a43138fe175b991ccacca8f1ff0c4623b7de6ccab5510634e'
    assert sha(fingerprints)==LIGAND
    eligible=~unrestricted(positions)
    owner=np.flatnonzero(eligible)
    mapped=np.full(h.n,-1,'i8');mapped[owner]=np.arange(len(owner))
    use=eligible[h.i];j=h.t[use];i=mapped[h.i[use]];y=h.y[use].astype('i1')
    known=h.px[use].astype('f')
    assert len(j)==690658 and len(owner)==440770
    def tensor(x,dtype):return torch.as_tensor(x,device=device,dtype=dtype)
    x=np.load(fingerprints,mmap_mode='r')
    query=tensor(h.query,torch.uint8)
    bank=tensor(x[h.lig[owner]],torch.uint8)
    response=torch.zeros((len(owner),S),dtype=torch.int8,device=device)
    response[tensor(i,torch.long),tensor(j,torch.long)]=tensor(2*y-1,torch.int8)
    pos=np.bincount(j,weights=y,minlength=S)
    count=np.bincount(j,minlength=S)
    base=np.stack([np.log((count+1)/(len(owner)-count+1)),np.log((pos+1.)/(len(owner)-pos+1.)),
           np.log((pos+1.)/(count-pos+1.)),np.zeros(S)],1).astype('f')
    def pool(label):
        key=y==label
        n=np.bincount(i[key],minlength=len(owner))
        return NS(start=tensor(n.cumsum()-n,torch.long),n=tensor(n,torch.long),
            target=tensor(np.r_[j[key],0],torch.long),px=tensor(np.r_[known[key],np.nan],torch.float))
    info=dict(identities=len(owner),measurements=len(i),active=int(y.sum()),weak=int((1-y).sum()),
       targets=int((count>0).sum()),positive_targets=int((pos>0).sum()),aliases=EXCLUSION,
       signed_indices=digest(np.column_stack([i,j,y])),historical=PROFILE,filter=FILTER,
       query=digest(h.query),ligand=LIGAND,eligible=digest(h.eligible))
    return NS(x=bank,query=query,response=response,positive=pool(1),weak=pool(0),n=len(owner),
        protein=h.material,baseline=tensor(base,torch.float),prior=count,valid=h.eligible,metadata=info)
class Layer(nn.Module):
    def __init__(self,d,heads,drop):
        super().__init__()
        self.projection=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d))
        self.output=nn.Sequential(nn.Linear(d,d),nn.Dropout(drop*.5))
        self.feed=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*4),nn.GLU(),
             nn.GELU(),nn.Dropout(drop),nn.Linear(d*2,d),nn.Dropout(drop*.4))
        self.heads=heads
    def forward(self,x):
        q,k,v=self.projection(x).reshape(*x.shape[:2],3,self.heads,-1).permute(2,0,3,1,4).unbind()
        y=F.scaled_dot_product_attention(q,k,v)
        x=x+self.output(y.transpose(1,2).flatten(2))
        return x+self.feed(x)
class Interaction(nn.Module):
    """Asymmetric modality tokens with ligand-specific cross attention."""
    def __init__(self,prior,width=192,heads=4,depth=3,protein_depth=2,drop=.24,
            cross=True,hypotheses=2,identities=True,dimensions=96):
        super().__init__()
        self.d=width;self.heads=heads;self.h=hypotheses;self.z=dimensions
        self.drop=drop;self.cross=cross;self.identities=identities
        self.views=nn.Parameter(torch.randn(5,2048,width)*.055)
        self.start=nn.LayerNorm(width)
        self.chemistry=nn.Sequential(*(Layer(width,heads,drop)for _ in range(depth)),nn.LayerNorm(width))
        self.chemical_tag=nn.Parameter(torch.randn(6,width)*.28)
        self.receptor_tag=nn.Parameter(torch.randn(5,width)*.28)
        self.ident=nn.Parameter(torch.randn(S,width)*.55)
        self.bio=nn.ModuleList([nn.Sequential(nn.Linear(c,width,bias=False),nn.LayerNorm(width))for c in (256,192,192,80)])
        self.receptor=nn.Sequential(*(Layer(width,heads,drop)for _ in range(protein_depth)),nn.LayerNorm(width))
        self.query=nn.Linear(width,4*hypotheses*dimensions,bias=False)
        self.key=nn.Linear(width,4*hypotheses*dimensions,bias=False)
        self.glue=nn.Linear(width,4*hypotheses)
        self.adjust=nn.Parameter(prior)
        self.conditional_KV=nn.Linear(width,width*2,bias=False)
        self.conditional_Q=nn.Linear(width,width,bias=False)
        self.pair=nn.Sequential(nn.Linear(width*4,width*2),nn.GLU(),nn.LayerNorm(width),
           nn.SiLU(),nn.Dropout(drop),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,4))
        self.competition=nn.Linear(width,1)
    def chemicals(self,q):
        u=unpack(q)
        if self.training:
            u=F.dropout(u,.085)*F.dropout(torch.ones_like(u[:,:,:1]),.045)
        x=torch.bmm(u.transpose(0,1),self.views).transpose(0,1)
        x=self.start(x)
        return self.chemistry(torch.cat([x.mean(1,keepdim=True),x],1)+self.chemical_tag)
    def targets(self,p):
        blocks=torch.stack([op(z)for op,z in zip(self.bio,p.split((256,192,192,80),dim=1))],1)
        if self.training:blocks=F.dropout(blocks,.06)
        ident=self.ident if self.identities else blocks.mean(1)
        return self.receptor(torch.cat([ident[:,None],blocks],1)+self.receptor_tag)
    def rough(self,x,p):
        n=len(x);h=self.h
        q=self.query(x[:,0]).view(n,4*h,self.z).transpose(0,1)
        k=self.key(p[:,0]).view(S,4*h,self.z).permute(1,2,0)
        raw=torch.bmm(q,k).float().reshape(4,h,n,S)/math.sqrt(self.z)
        gate=self.glue(x[:,0]).float().reshape(n,4,h).permute(1,2,0).softmax(1)
        score=(raw*gate[:,:,:,None]).sum(1).permute(1,2,0)
        return score+self.adjust
    def condition(self,x,p,columns):
        n,m=columns.shape
        if not self.cross:
            return torch.zeros((n,m,4),device=x.device)
        # Every chemistry profile is shared by the selected receptor set.
        # One expensive projection per ligand and per receptor, then gather.
        edges=self.conditional_Q(p)[columns].reshape(n,m*5,self.heads,-1).transpose(1,2)
        k,v=self.conditional_KV(x).reshape(n,6,2,self.heads,-1).permute(2,0,3,1,4).unbind()
        context=F.scaled_dot_product_attention(edges,k,v).transpose(1,2).reshape(n,m,5,self.d)
        target=p[columns]
        gate=self.competition(context*target).float().softmax(2)
        focus=(gate*context).sum(2)
        mix=(gate*target*context).sum(2)
        ligand=x[:,0,None].expand(n,m,self.d)
        recipient=target[:,:,0]
        return self.pair(torch.cat([focus,mix,ligand*recipient,(ligand-recipient).abs()],2)).float()
def sample(pool,q):
    n=pool.n[q];mask=n>0
    point=pool.start[q]+(torch.rand(len(q),device=q.device)*n).long()
    receptor=torch.where(mask,pool.target[point],0)
    px=torch.where(mask,pool.px[point],float('nan'))
    return receptor,mask,px
def masked(x,m):return (x*m).sum()/m.sum().clamp_min(1)
def loss(net,d,protein,q,c):
    ligand=net.chemicals(d.x[q]);targets=net.targets(protein)
    score=net.rough(ligand,targets)
    y=d.response[q];reported=(y!=0).float();active=(y>0).float()
    observation,direct,sign,potency=score.unbind(2)
    def proper(logits,labels):
        value=F.softplus(logits)-logits*labels
        return (value.sum(1)/(1.+labels.sum(1))).mean()
    exposed=proper(observation,reported);effect=proper(direct,active)
    conditional=(((F.softplus(sign)-sign*active)*reported).sum(1)/reported.sum(1)).mean()
    # For exposure and ranking, unreported hard decoys compete for slots.
    # The polarity and potency channels see only measured endpoints.
    a,ma,pa=sample(d.positive,q);w,mw,pw=sample(d.weak,q)
    with torch.no_grad():
        noise=torch.rand_like(direct).clamp_min_(1.e-6)
        noisy=direct+.35*observation-.25*torch.log(-torch.log(noise))
        ids=torch.topk(noisy.masked_fill(y!=0,-1.e4),c.hard,1).indices
        columns=torch.cat([a[:,None],w[:,None],ids],1)
    gathered=score[torch.arange(len(q),device=q.device)[:,None],columns]
    residual=net.condition(ligand,targets,columns)
    local=gathered+residual
    r,utility,answer,binding=local.unbind(2)
    def compete(values,allow):
        upper=torch.logsumexp(values[:,2:],dim=1)
        return masked(F.softplus(upper-values[:,0]),allow)
    ranking=compete(utility,ma)
    measured=.5*(compete(r,ma)+masked(F.softplus(torch.logsumexp(r[:,2:],1)-r[:,1]),mw))
    fit=.5*(masked(F.softplus(-answer[:,0]),ma)+masked(F.softplus(answer[:,1]),mw))
    contrast=answer[:,0]-answer[:,1]
    order=utility[:,0]-utility[:,1]
    paired=masked(F.softplus(-contrast)+.5*F.softplus(-order),ma&mw)
    observed=torch.stack([pa,pw],1)
    m=torch.stack([ma,mw],1)&observed.isfinite()
    values=(torch.nan_to_num(observed,nan=6.)-6.).clip(-4.,5.)
    dose=masked(F.smooth_l1_loss(binding[:,:2],values,reduction='none'),m)
    penalty=residual.square().mean()
    terms=torch.stack([exposed,effect,conditional,ranking,measured,fit,paired,dose,penalty])
    return (terms*score.new_tensor(c.weights)).sum(),terms
