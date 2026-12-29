"""Peer-aware temporal gain and admission with matched private controls.

Every candidate has a direct historical assay profile and a separate
profile pooled across other owner representatives in its submitted library.
All arrays are derived from molecular chemistry and earlier assays. Peer
information can be removed without changing receptor parameterization or
the number of hidden units.
"""
from prospect_model22 import Forecast as Single,Block,loss,torch,nn,F
class Exposure(nn.Module):
    def __init__(self,d,drop):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(64,d),nn.LayerNorm(d),nn.SiLU(),Block(d,drop),nn.LayerNorm(d))
        self.peer=nn.Sequential(nn.Linear(48,d),nn.LayerNorm(d),nn.SiLU(),Block(d,drop),nn.LayerNorm(d))
        self.strength=nn.Sequential(nn.Linear(3*d,2*d),nn.GLU(),nn.LayerNorm(d),
                   nn.Linear(d,d),nn.Sigmoid())
        self.fusion=nn.Sequential(nn.Linear(4*d,d),Block(d,drop),nn.LayerNorm(d))
    def forward(self,x):
        a,b=x.split((64,48),-1)
        base,pool=self.local(a),self.peer(b)
        gate=self.strength(torch.cat([base,pool,base*pool],-1))
        return self.fusion(torch.cat([base,pool*gate,base*pool,base-pool],-1))
class Forecast(Single):
    def __init__(self,d=144,drop=.24,scope='network',dual=False,**kwargs):
        super().__init__(d=d,drop=drop,**kwargs)
        self.scope=scope
        assert scope in ('network','private','rescue','fixed','rotate','unmatched')
        if dual:self.sample=Exposure(d,drop*.58)
        else:self.sample[0]=nn.Linear(112,d)
    def forward(self,bits,index,assay,target):
        n,k=index.shape
        assert k==80 and assay.shape==(n,k,112)
        if self.scope in ('private','fixed'):
            index=index.masked_fill(torch.arange(k,device=index.device)>=64,-1)
        if self.scope in ('private','rescue'):
            assay=torch.cat([assay[:,:,:64],torch.zeros_like(assay[:,:,64:])],2)
        if self.scope in ('rotate','unmatched'):
            mask=index>=0
            if self.scope=='rotate':
                # Rotate only populated entries. The candidate collection
                # and multiset of peer profiles are otherwise preserved.
                ordinals=torch.arange(k,device=index.device).expand(n,k)
                mapping=(ordinals+(~mask).long()*k).argsort(1)
                count=mask.sum(1,keepdim=True)
                rank=mask.long().cumsum(1)-1
                shifted=(rank+(count//2).clamp(min=1))%count
                origin=mapping.gather(1,shifted)
                scores=assay[:,:,64:].gather(1,origin[:,:,None].expand(-1,-1,48))
            else:
                scores=assay[:,:,64:].roll(1,1)
            assay=torch.cat([assay[:,:,:64],scores*mask[:,:,None]],2)
        return super().forward(bits,index,assay,target)
