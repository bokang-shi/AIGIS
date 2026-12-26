"""Independent Prediction combining candidates from three frozen scorers.

Each molecule is processed with its own evidence only. No labels, assay rows,
training evaluation sites, panel indicators, target preferences or fine tuning
enter the functions in this module. The ranking budget remains ten.
"""
import numpy as np

def first(x,k=10):
 """Take the first k valid, distinct candidates with stable tie handling."""
 out=np.empty((len(x),k),'i4')
 for start in range(0,len(x),768):
  z=x[start:start+768]
  ok=(z>=0)&~np.tril(z[:,:,None]==z[:,None,:],-1).any(2)
  if not np.all(ok.sum(1)>=k):raise ValueError('Too few distinct candidates')
  out[start:start+len(z)]=z[ok&(ok.cumsum(1)<=k)].reshape(len(z),k)
 return out

def offer(z,allow):return np.where(allow[:,None],z,-1)
def rankof(ids,keys):
 a=(ids[:,:,None]==keys[:,None,:])
 return np.where(a.any(2),a.argmax(2)+1,100).astype('f')
def interleave(a,b):
 return np.stack([a,b],2).reshape(len(a),-1)
def evidence(seq,keys,v,default=.0):
 eq=(seq[:,:,None]==keys[:,None,:])
 return np.where(eq.any(2),np.take_along_axis(v,eq.argmax(2),1),default)

def discovery(site,site_all,cover,cover_all,empirical,priority):
 # Conditional ranks permit access to the less-studied candidates. Absolute
 # support benefits candidates that also appear in full-axis top positions.
 pool=first(interleave(site,cover),12)
 a=rankof(pool,site);b=rankof(pool,cover)
 joint=(a<100)&(b<100)
 visible=(rankof(pool,site_all)<100)|(rankof(pool,cover_all)<100)
 pair=(rankof(pool,site_all)<100)&(rankof(pool,cover_all)<100)
 reported=rankof(pool,empirical)<4
 familiar=rankof(pool,priority)<5
 def weight(r):return np.where(r<100,r**(-.71),.0)
 z=weight(a)+weight(b)+.18*joint+.15*visible+.25*pair+.30*reported+.28*familiar
 order=np.argsort(-z,axis=1,kind='stable')
 return np.take_along_axis(pool,order,1),np.take_along_axis(z,order,1)

def facts(p,combined,sharp,ids,v,union,scores,known,empirical,relative,margin,site,site_all,cover_standard_off,cover_standard,cover_standard_leaders):
 n=len(p)
 if not (p.shape==combined.shape==sharp.shape==(n,10)and ids.shape==(n,24)and v.shape==(n,24,18)
          and scores.shape==(n,2,12,3)and union.shape==(n,2,12)and known.shape==(20429,)
          and site.shape==cover_standard_off.shape==(n,12)and cover_standard.shape==(n,10)
          and site_all.shape==(n,12)and margin.shape==relative.shape==(n,)and cover_standard_leaders.shape==(n,3)):
  raise ValueError('Mismatched ranks')
 if not known[combined].all()or known[empirical].any()or known[site].any()or known[cover_standard_off].any():
  raise ValueError('Mismatched roles')
 if not all(np.isfinite(z).all()for z in (v,scores,margin,relative,cover_standard_leaders)):raise ValueError('Missing inputs')
 chem=combined
 active=v.astype('f')
 close=active[:,0,13]
 support=active[:,0,15]
 strength=active[:,0,3]
 contact=empirical[:,:1]
 teacher=p[:,:1]
 consensus=chem[:,0]==sharp[:,0]
 on=known[teacher[:,0]]
 report,sign,returned=np.moveaxis(scores.astype('f'),-1,0)
 utility=.5*report*sign+.5*returned
 d,t=utility.max(2).T
 cover=cover_standard_off
 sc,z=discovery(site,site_all,cover,cover_standard,empirical,p)
 confirm=(site==contact).any(1)|(cover==contact).any(1)
 multiple=(site==contact).any(1)&(cover==contact).any(1)
 paired=(sc[:,0,None]==site[:,:3]).any(1)&(sc[:,0,None]==cover[:,:3]).any(1)
 vivid=(margin>1.1)&(relative>.72)&(close<.62)
 limited=(d<.15)
 low=(d<.075)&(support<.44)&(strength<1.32)
 dilute=(support<.36)&(close<.43)
 stable=(support>.40)|(close>.5)|(strength>1.28)
 empirical_head=vivid|(limited&confirm&(relative>.5))
 signal=~on&((t>.01)|(relative<.74))&(close<.65)
 physical=(d<.1)&((~stable&~consensus)|dilute)
 return locals()

def comparisons(**features):
 d=facts(**features)
 p=d['p'];chem=d['chem'];known=d['known']
 contact=d['contact'];signal=d['signal'];emp=d['empirical_head']
 z=d['z'];sc=d['sc']
 low=d['low'];limited=d['limited'];physical=d['physical']
 teacher=d['teacher']
 both=d['paired']
 def k(*a):return first(np.column_stack(a))
 def route(primary,early,more,body,present,priority=p,leaders=sc):
  return k(offer(contact,present),offer(teacher,primary),offer(leaders[:,:1],early),
           body[:,:1],offer(leaders[:,:2],more),body[:,1:3],offer(leaders[:,2:5],more),
           priority[:,:3],body,priority)
 # Compare real fixed admissions with identical priors and either or both
 # unlabelled structural rankings. Additional methods change only the gate.
 window=signal&(~emp|(d['relative']<.65))
 keep=limited&(d['close']<.52)&(d['support']<.55)
 yield 'single_site',route(window,physical&both,keep,chem,emp,leaders=d['site'])
 yield 'single_projection',route(window,physical&both,keep,chem,emp,leaders=d['cover'])
 yield 'pairs',route(window,physical&both,keep,chem,emp)
 yield 'responsive',route(window,physical,keep,chem,emp)
 yield 'selective',route(window,physical&both,low,chem,emp&d['confirm'])
 yield 'protected',route(window&~d['stable'],low&both,physical,chem,emp&d['confirm'])
 def place(leading,head,open0,open1,open2,body=chem,leaders=sc,take=5):
  return k(offer(contact,leading),offer(teacher,head),offer(leaders[:,:1],open0),body[:,:1],
           offer(leaders[:,:2],open1),body[:,1:2],offer(leaders[:,2:4],open1),
           offer(leaders[:,4:take],open2),body[:,2:4],offer(p[:,:2],open1),body,p)
 yield 'broad',place(emp,window,physical,keep,low,take=8)
 yield 'balanced',place(emp,window,physical,keep,low)
 yield 'precise',place(emp&d['confirm'],window,d['dilute']&low,low,low)
 yield 'detector',place(emp&d['confirm'],window,physical,keep,low,take=8)
 yield 'majority',place(emp&d['confirm'],window,low&both,keep,low,take=8)
