"""A six-view conditional encoder for the paired geometry experiment.

Identical parameterization for missing, topological, true, rearranged and
paired conditional descriptors. Each has five binary fingerprint views.
A shared receptor bank produces report, active, measured-sign and pX heads.
"""
import math,torch
from torch import nn
import torch.nn.functional as F
from fragment_net22 import Residual,objective
from themes22 import unpack
class Attend(nn.Module):
    def __init__(self,d=192,n=4,p=.14):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.heads=n
        self.qkv=nn.Linear(d,d*3,bias=False)
        self.merge=nn.Sequential(nn.Linear(d,d),nn.Dropout(p))
        self.out=Residual(d,p)
    def forward(self,t):
        b,l,d=t.shape
        q,k,v=self.qkv(self.norm(t)).view(b,l,3,self.heads,-1).permute(2,0,3,1,4).unbind(0)
        w=F.scaled_dot_product_attention(q,k,v)
        return self.out(t+self.merge(w.transpose(1,2).reshape(b,l,d)))
class Geometry(nn.Module):
    def __init__(self,prior,d=192,depth=2,stem=640,r=160,drop=.26):
        super().__init__()
        self.offsets=nn.Parameter(prior.clone())
        self.endpoint=nn.Parameter(torch.tensor(.2))
        self.rank=r
        self.views=nn.Parameter(torch.randn(5,2048,d)/math.sqrt(100.))
        self.view_norm=nn.LayerNorm(d)
        self.key=nn.Parameter(torch.randn(1,6,d)*.4)
        self.shape=nn.Sequential(nn.Linear(732,d,bias=False),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d))
        self.anchors=nn.Sequential(*(Attend(d)for k in range(depth)),nn.LayerNorm(d))
        self.vector=nn.Sequential(nn.Dropout(.12),nn.Linear(6*d,stem),
              Residual(stem,drop),Residual(stem,drop),nn.LayerNorm(stem),nn.Dropout(.11),nn.Linear(stem,4*r))
        self.protein=nn.Sequential(nn.Linear(720,384,bias=False),nn.LayerNorm(384),nn.SiLU(),
              nn.Dropout(.17),nn.Linear(384,4*r,bias=False))
        self.target=nn.Parameter(torch.randn(len(prior),4*r)*.35)
        self.normal=nn.LayerNorm(r)
        self.dropout=nn.Dropout(.09)
        self.down=nn.Parameter(torch.tensor([.8,.8,.6,.32]))
    def encode(self,fp,shape):
        x=unpack(fp)
        if self.training:x=F.dropout(x,.063)
        v=self.view_norm(torch.bmm(x.transpose(0,1),self.views).transpose(0,1))
        a=self.shape(shape)
        tokens=torch.cat([v,a[:,None,:]],1)
        if self.training:tokens=tokens*F.dropout(torch.ones_like(tokens[:,:,:1]),.05)
        h=self.anchors(tokens+self.key)
        return self.vector(h.flatten(1)).reshape(-1,4,self.rank).transpose(0,1)
    def bank(self,protein):
        raw=self.protein(protein)+self.target
        return self.dropout(self.normal(raw.reshape(-1,4,self.rank))).permute(1,2,0)
    def forward(self,fp,shape,protein):
        z=torch.bmm(self.encode(fp,shape),self.bank(protein)).float()*(self.rank**-.5)
        return z.permute(1,2,0)*self.down+self.offsets
