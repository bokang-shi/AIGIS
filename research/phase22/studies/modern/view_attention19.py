"""Attention to the molecular evidence sources, independently for each receptor."""
import argparse,shutil
import numpy as np
import torch
from torch import nn
from math import sqrt
import episode_d19 as episode
from episode_d19 import train,T,Episodic
from response_head19 import bit
ARMS=['receptorV','moleculeV','permutedV']
class Attention(Episodic):
 def __init__(self,mean,relation,support,arm):
  nn.Module.__init__(self)
  self.arm=arm;d=192;hidden=448;local=64;views=5
  self.register_buffer('mean',mean)
  self.register_buffer('inverse',(mean*(1.-mean)+.018).pow(-.38))
  self.register_buffer('bit',bit())
  v=torch.tensor(relation,dtype=torch.float32)
  if arm=='permutedV':v=v[np.random.default_rng(814387).permutation(T)]
  self.register_buffer('rel',v)
  c=torch.as_tensor(support,dtype=torch.float32)
  self.register_buffer('confidence',torch.sqrt(c/(c+11.))[:,None])
  self.register_buffer('share',(.5+.5*torch.rsqrt(1.+c/40.))[:,None])
  self.register_buffer('source',(.55*(c+1.).log())[None,None,:])
  self.stem=nn.Parameter(torch.randn(views,2048,d)/sqrt(2048))
  self.tower=nn.Sequential(nn.LayerNorm(d),nn.SiLU(),nn.Dropout(.24),nn.Linear(d,d),nn.LayerNorm(d),nn.SiLU())
  self.mixed=nn.Sequential(nn.Linear(views*d,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Dropout(.22))
  self.refine=nn.Sequential(nn.Linear(hidden,2*hidden),nn.GLU(),nn.LayerNorm(hidden),nn.SiLU(),nn.Dropout(.22))
  self.adapt=nn.Linear(hidden,d)
  self.shared=nn.Linear(hidden,8*local)
  self.per_view=nn.Sequential(nn.LayerNorm(d),nn.Dropout(.16),nn.Linear(d,2*local))
  # First key selects the view, second emits the signed evidence for that view.
  self.allocation=nn.Linear(d,1)
  self.target=nn.Parameter(torch.randn(T,2*local)*.08)
  self.protein=nn.Sequential(nn.Linear(v.shape[1],2*local,bias=False))
  nn.init.normal_(self.protein[0].weight,std=.09)
  self.bias=nn.Parameter(torch.zeros(1,8,T))
  self.mix=nn.Parameter(torch.tensor([.25,.46,1.,.12,.12,.12,.12,0.])[None,:,None])
  self.potency=nn.Linear(hidden,5);self.width=nn.Parameter(torch.zeros(4))
 def forward(self,x):
  n=len(x)
  b=self.bit[x.long()].flatten(2)
  h=(b-self.mean)*self.inverse
  # Use batched maps across the evidence types, with no cross-query reduction.
  r=torch.bmm(h.transpose(0,1),self.stem).transpose(0,1)
  y=self.tower(r)
  if self.training:
   drop=torch.rand((n,5,1),device=x.device)<.10
   drop[:,0]=False
   y=y.masked_fill(drop,0.)
  merged=self.mixed(y.flatten(1))
  merged=merged+self.refine(merged)
  u=y+.4*self.adapt(merged)[:,None,:]
  view=self.per_view(u);key,local=view.chunk(2,-1)
  receptor=self.confidence*self.target+self.share*self.protein(self.rel).float()
  gate,value=receptor.chunk(2,-1)
  base=self.shared(merged).reshape(n,8,-1)@value.T
  # This multiplication allows identical dropout and optimisation schedules in the ablations.
  attn=(key@gate.T)*float(self.arm!='moleculeV')+self.allocation(y)
  if self.training:attn=attn.masked_fill(drop,-1000.)
  weights=torch.softmax(attn.float(),1)
  evidence=(weights*(local@value.T).float()).sum(1)
  logits=base.float()+self.bias+self.mix*evidence[:,None]
  return logits,self.potency(merged).float()

def protocol():
 train.ARMS=ARMS
 train.CODE=train.CODE+['EPISODIC_RESPONSE.md','episode_d19.py','VIEW_ATTENTION.md','view_attention19.py']
 train.Predictor=Attention;train.dataset=episode.data;train.batch=episode.batch;episode.ACTIVE='acrossD'

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--smoke',action='store_true')
 p.add_argument('--arms',default=','.join(ARMS))
 p.add_argument('--seeds',default='731921,832367,901213')
 args=p.parse_args();protocol()
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 if not args.smoke:
  assert torch.cuda.is_available()
  torch.set_float32_matmul_precision('highest')
  torch.cuda.set_per_process_memory_fraction(.73)
 device='cpu'if args.smoke else 'cuda'
 with train.threadpool_limits(limits=2):
  z=train.history(episode.data(False),device,args.smoke)
  for seed in map(int,args.seeds.split(',')):
   assert seed in (731921,832367,901213)
   for arm in args.arms.split(','):
    assert arm in ARMS
    if not args.smoke:assert shutil.disk_usage(str(train.MODEL)).free>4.6*2**30
    train.train(z,arm,seed,args.smoke,device)
    train.gc.collect()
    if not args.smoke:torch.cuda.empty_cache()
if __name__=='__main__':main()
