"""Historical selectivity by matched two-ligand, two-receptor contrasts.

Each reversal uses all four observed labels. A difference of differences
cancels any fixed marginal propensity for a target or a ligand. The
independent readout always scores one molecule against the entire axis.
"""
from themes22 import nn,F,unpack,torch,math
from geo_net22 import Attend
from fragment_net22 import Residual
class FourWay(nn.Module):
    def __init__(self,base,d=224,latent=704,r=128,hypotheses=3,rate=.25,identity=True):
        super().__init__()
        self.r=r;self.e=hypotheses;self.p=rate;self.identity=identity
        self.views=nn.Parameter(torch.randn(5,2048,d)*.052)
        self.norm=nn.LayerNorm(d)
        self.modes=nn.Parameter(torch.randn(5,d)*.28)
        self.ligands=nn.Sequential(Attend(d,4,rate*.65),Attend(d,4,rate*.65),
             nn.Flatten(start_dim=1),nn.LayerNorm(5*d),nn.Dropout(rate*.46),
             nn.Linear(5*d,latent),Residual(latent,rate),Residual(latent,rate),nn.LayerNorm(latent))
        self.identity_table=nn.Parameter(torch.randn(len(base),d)*.42)
        self.projections=nn.ModuleList([nn.Sequential(nn.Linear(dim,d,bias=False),nn.LayerNorm(d))
                                         for dim in (256,192,192,80)])
        self.order=nn.Parameter(torch.randn(5,d)*.24)
        self.receptors=nn.Sequential(Attend(d,4,rate*.55),Attend(d,4,rate*.55))
        self.inputs=nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,d),nn.GELU(),Residual(d,rate*.67),nn.LayerNorm(d))
        width=(3+2*self.e)*r
        self.ask=nn.Sequential(nn.Dropout(rate*.35),nn.Linear(latent,width))
        self.key=nn.Linear(d,width,bias=False)
        self.task_norm=nn.LayerNorm(r)
        self.amp=nn.Parameter(torch.tensor([.72,.79,.39,.72,.52]))
        self.bias=nn.Parameter(base.clone())
    def ligand(self,bits):
        x=unpack(bits)
        if self.training:x=F.dropout(x,.077)*F.dropout(torch.ones_like(x[:,:,:1]),.045)
        tokens=self.norm(torch.bmm(x.transpose(0,1),self.views).transpose(0,1))
        item=self.ligands(tokens+self.modes)
        return self.ask(item).view(len(item),-1,self.r).transpose(0,1)
    def receptor(self,profile):
        features=profile.split([256,192,192,80],dim=1)
        state=torch.stack([p(x)for p,x in zip(self.projections,features)],1)
        if self.training:state=state*F.dropout(torch.ones_like(state[:,:,:1]),.08)
        target=self.identity_table if self.identity else state.mean(1)
        controls=self.receptors(torch.cat([target[:,None],state],1)+self.order)
        raw=self.key(self.inputs(torch.cat([controls[:,0],controls[:,1:].mean(1)],1)))
        return F.dropout(self.task_norm(raw.view(len(profile),-1,self.r)),.08,self.training).permute(1,2,0)
    def rank(self,query,table):
        # Distinct affinities gate the conditional activity experts for
        # each particular ligand and receptor, rather than each row.
        val=torch.bmm(query,table).float()*self.r**-.5
        survey,positive,potency=val[:3].unbind()
        compatibility,experts=val[3:].split(self.e,0)
        preference=(torch.softmax(compatibility*self.amp[4],dim=0)*experts).sum(0)
        fields=(survey*self.amp[0],positive*self.amp[1],preference*self.amp[3],potency*self.amp[2])
        return torch.stack(fields,-1)+self.bias
    def forward(self,bits,profile):
        return self.rank(self.ligand(bits),self.receptor(profile))
def loss(scores,entry,opposition,weights,power=.75):
    pairs=len(opposition);h=len(scores)-2*pairs
    r,a,s,v=scores[:h].unbind(2)
    q=entry.row;rows=entry.observed
    t=rows[:,0].long();y=(rows[:,1]>0).float()
    def total(x):return x.new_zeros(h).index_add_(0,q,x)
    shown=total(torch.ones_like(y));yes=total(y)
    survey=(F.softplus(r).sum(1)-total(r[q,t]))/shown.pow(power)
    active=(F.softplus(a).sum(1)-total(a[q,t]*y))/yes.clamp_min(1.).pow(power)
    ranked=total(y*(torch.logsumexp(a,1)[q]-a[q,t]))/yes.clamp_min(1.).pow(power)
    sign=total(F.softplus(s[q,t])-y*s[q,t])/shown.pow(power)
    quant=total(rows[:,3]*F.smooth_l1_loss(v[q,t],rows[:,2],reduction='none',beta=.55))/shown.pow(power)
    profile=(s[q,t]+.50*v[q,t]).clip(-9.,9.)
    within=torch.log1p(total(y*torch.exp(-profile))*total((1.-y)*torch.exp(profile)))
    # Each selected ligand A is active at t and weak at u. B has the
    # opposite observations. The target-specific and shared biases cancel.
    idx=torch.arange(pairs,device=scores.device)
    one,two=opposition.T
    def paired(x):
        pro=x[h+idx,one];anti=x[h+idx,two]
        other=x[h+pairs+idx,two];versus=x[h+pairs+idx,one]
        dx=pro-anti;dy=other-versus
        ordinal=.5*(F.softplus(-dx)+F.softplus(-dy))
        direction=F.softplus(.3-(dx+dy)*.64)
        column=.5*(F.softplus(.18+versus-pro)+F.softplus(.18+anti-other))
        return ordinal,direction,column
    balance,contrast,targets=paired(scores[:,:,2]+.35*scores[:,:,3])
    _,signal,competing=paired(scores[:,:,1])
    parts=(survey,active,ranked,sign,quant,within,balance,contrast,targets,signal,competing)
    terms=torch.stack([a.mean()for a in parts])
    return (terms*terms.new_tensor(weights)).sum(),terms.detach()
