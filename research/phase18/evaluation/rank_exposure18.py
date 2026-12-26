"""Use prior structural exposure to separate empirical and projected nominations.

Label-free Independent Prediction only. A candidate with an older structure
can arrive from the historical template list, the projected ranking or the
local site ranking. Stable deduplication protects complementary evidence.
"""
from rank_structural18 import facts,first,rankof,evidence,offer
import numpy as np

def signs(q,mode):
 """Deprioritize donor candidates with mutually corroborated weak evidence."""
 chem=q['combined'];ids=q['ids'];known=q['known'];p=q['p'];v=q['v'].astype('f')
 if mode=='none':return chem
 u=q['union'][:,0];heads=q['scores'][:,0].astype('f')
 pool=np.column_stack((chem,np.where(known[p],p,-1),u,q['sharp']))
 history=np.where(v[:,:,0]>0,ids,-2)
 a=evidence(pool,history,.4*v[:,:,4]+.4*v[:,:,5]+.2*v[:,:,6],.5)
 pot=evidence(pool,history,v[:,:,10],.0)
 report=evidence(pool,u,heads[:,:,0],0.)
 sign=evidence(pool,u,heads[:,:,1],.5)
 supported=.65*a+.35*sign
 veto=(a<.22)&(sign<.52)
 if mode=='weak':veto=(a<.33)&(sign<.57)
 if mode=='potent':veto=(a<.35)&(sign<.6)&(pot<.04)
 if mode=='strict':veto=(supported<.36)&(sign<.75)
 r=rankof(pool,chem)
 strength=(r<100)*r**(-.6)
 # Stable order among safe candidates in the original ten. Fill from the
 # same ranked evidence, placing a vetoed head last only on the lower nine.
 reserve=np.where(r<100,.0,.08*sign+.06*a+.07*pot+.04*report)
 order=np.where(pool>=0,2.+strength+reserve-1.5*(veto&(r>1)),-50.)
 return first(np.take_along_axis(pool,np.argsort(-order,axis=1,kind='stable'),axis=1))

def tagged_order(cover,tagged):
 available=tagged[cover]
 k=np.argsort(~available,axis=1,kind='stable')
 return np.take_along_axis(np.where(available,cover,-1),k,1)

def context(q,tagged,fit=None):
 site=q['site'];cover=q['cover']
 projected=tagged_order(cover,tagged)
 contact=q['contact'];p=q['teacher']
 u=q['t'];d=q['d'];r=q['relative'];gap=q['margin'];dense=q['support'];broad=q['strength']
 reliable=(d>=.2)|(dense>=.62)|(q['close']>=.60)
 scarce=(d<.10)&(dense<.45)&(broad<1.32)
 sparse=(d<.15)&(dense<.53)
 uncommitted=(d<.12)&(broad<1.18)&(dense<.36)
 generic=(gap<.9)&(r>=.65)
 unbacked=(~q['consensus'])&scarce&generic
 isolated=(r<.76)&(u>.012)&(~q['on'])&(q['close']<.62)
 fixed=isolated&(r>.28)
 eligible=(~q['on'])&(r<.82)&(q['close']<.65)
 agree=((site==contact).any(1)|(cover==contact).any(1))
 twin=((site==contact).any(1)&(cover==contact).any(1))
 decisive=agree&(gap>.65)&(d<.15)
 sharp=(gap>1.1)&(r>.72)&(q['close']<.62)
 front=(decisive|sharp|twin)&(r>.6)
 protect=(decisive|twin)&(d<.15)&(r>.65)
 support=(gap>.55)&agree&(r>.55)
 exposed=(d<.11)&(broad<1.29)
 substitute=(~reliable)&(q['close']<.5)&((d<.15)|~q['consensus'])
 preferred=(q['dilute']|~q['consensus'])&(d<.10)&(gap<.8)
 return locals()

def plan(g,body,position,receiver,early,mask,depth,late,companion,book=None):
 site,projected=(g['site'],g['projected'])if book is None else book
 c=g['contact'];p=g['p']
 # Two views have distinct strengths. The learned site view enters before
 # a disjoint projection, with support-sensitive allocation of later ranks.
 first_offer=offer(site[:,:1],early)
 rows=[offer(c,position),offer(p,receiver),first_offer,body[:,:1],
       offer(c,companion),offer(site[:,:1],mask),offer(projected[:,:1],mask),
       body[:,1:2],offer(site[:,1:3],depth),offer(projected[:,1:2],depth),
       offer(site[:,3:5],late),offer(projected[:,2:3],late),body[:,2:3],
       offer(site[:,5:8],late),body]
 return first(np.column_stack(rows))

def combine(tagged,**inputs):
 q=facts(**inputs)
 g=context(q,tagged)
 open1=g['scarce'];open2=g['sparse'];reserve=g['exposed']
 off=np.zeros(len(open1),bool)
 for mode in ('none','sign','weak','strict','potent'):
  z=signs(q,mode)
  yield 'act_'+mode,plan(g,z,g['front'],g['isolated'],g['unbacked'],open1,open2,reserve,g['support'])
  if mode!='sign':continue
  yield 'reference',plan(g,z,g['front'],g['isolated'],g['unbacked'],open1,open2,reserve,g['support'],(g['site'],g['cover']))
  yield 'reverse',plan(g,z,g['front'],g['isolated'],g['unbacked'],open1,open2,reserve,g['support'],(g['projected'],g['site']))
  yield 'concise',plan(g,z,g['protect'],g['fixed'],off,off,open1,reserve,off)
  yield 'guarded',plan(g,z,g['protect'],g['fixed'],g['unbacked'],g['uncommitted'],open1,reserve,off)
  yield 'agree',plan(g,z,g['protect'],g['fixed'],g['preferred'],open1,open2,reserve,g['support'])
  yield 'front',plan(g,z,g['front'],g['eligible'],g['preferred'],open2,open2,open1,g['support'])
  yield 'tail',plan(g,z,g['front'],g['isolated'],off,off,g['substitute'],open1,g['support'])
  yield 'reach',plan(g,z,g['front'],g['eligible'],g['preferred'],g['substitute'],~g['reliable'],open2,g['support'])
if __name__=='__main__':
 from rank_spatial_eval18 import explore
 explore(combine,'exposure')
