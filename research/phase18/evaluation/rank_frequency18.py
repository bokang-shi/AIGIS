"""Evaluate the contribution of historical nomination frequencies.

Each nomination is compared with prior support from a fixed pool of 16,384
unlabelled historical fingerprints. The two signs of the adjustment are
separate exploratory hypotheses, recognition and library-popularity bias.
"""
from rank_exposure18 import facts,first,offer,signs,context,tagged_order,rankof
import numpy as np

def ranked(g,tagged,freq,direction):
 site=g['site'];cover=g['cover']
 def adjust(a,k):
  r=np.arange(1.,13.)[None,:]
  p=freq[k][a]
  rr=freq[k+'_rr'][a]
  # A measured protein excludes the possibility of no prior support. The
  # shrinkage of the log frequencies avoids a discontinuity for a new row.
  support=.6*np.log1p(p)+.4*np.log1p(2.*rr)
  z=-np.log(r+.3)+direction*.43*support
  if k=='cover_standard':z+=4.*tagged[a]
  ix=np.argsort(-z,axis=1,kind='stable')
  return np.take_along_axis(a,ix,axis=1)
 sites=adjust(site,'site')
 projected=tagged_order(adjust(cover,'cover_standard'),tagged)
 return sites,projected

def candidates(q,g,tagged,freq,direction):
 site,proj=ranked(g,tagged,freq,direction)
 low=(g['d']<.12)&(g['dense']<.46)&(g['broad']<1.34)
 emph=(g['d']<.06)&(g['dense']<.37)&(g['broad']<1.28)
 confident=(g['d']>=.18)|(g['dense']>.72)
 tagged_choice=g['contact'];teacher=g['p']
 r=g['r'];gap=g['gap'];contact=(r>.62)&(gap>.44)
 confirm=(g['site']==g['contact']).any(1)
 verify=(g['cover']==g['contact']).any(1)
 # Distinct interventions at entry and promotion. The primary arbiter is
 # confidence from the fixed bank, never prevalence on the testing roster.
 structural=(g['sharp']|(confirm&contact)|g['twin'])&(g['d']<.17)
 both=(g['twin']|(confirm&contact))&(g['d']<.15)
 novel=(~q['on'])&(g['u']>.012)&(r<.76)&(q['close']<.62)
 tight=novel&(r>.28)
 first=(g['d']<.075)&(gap<.6)&(r>.6)&(~q['consensus'])&low
 mixed=(g['d']<.15)&(q['close']<.5)&(g['dense']<.52)
 license=(g['d']<.15)&((q['close']<.44)|(g['broad']<1.15))
 trigger=(g['d']<.20)&(gap>.4)&(verify|confirm)&(r>.60)
 available=~confident
 null=np.zeros(len(available),bool)
 return locals()

def merge(d,base,style='equal'):
 site=d['site'];proj=d['proj']
 e=d['tagged_choice'];p=d['teacher']
 limited=d['low'];scarce=d['emph']
 regular=d['mixed'];widest=d['available']
 enter=d['structural'];pivot=d['novel'];opportunity=d['first'];backup=d['trigger']
 start=limited
 forward=scarce
 depth=regular
 far=d['license']
 if style=='all':
  start=regular;forward=limited;depth=widest;far=regular
 if style=='guard':
  enter=d['both'];pivot=d['tight'];opportunity=d['null'];backup=d['null']
  start=d['null'];forward=d['null']
 if style=='sign':
  enter=d['both'];pivot=d['tight'];backup=d['null']
 if style=='protect':
  enter=d['both'];pivot=d['novel'];opportunity=d['null'];backup=d['trigger']
  start=d['null'];forward=d['null']
 if style=='rapid':
  start=regular;forward=d['low'];depth=widest;far=regular
  opportunity=scarce&d['g']['generic']
 if style=='yield':
  start=d['null'];forward=d['null'];opportunity=d['null']
 if style=='projected':
  site,proj=proj,site
 if style=='core':
  pivot=d['null']
 if style=='unsupported':
  enter=d['null'];pivot=d['null'];backup=d['null']
 if style=='only_site':proj=np.full_like(proj,-1)
 if style=='only_projected':site=np.full_like(site,-1)
 return first(np.column_stack([
   offer(e,enter),offer(p,pivot),offer(site[:,:1],opportunity),
   base[:,:1],offer(e,backup),offer(site[:,:1],start),offer(proj[:,:1],forward),
   base[:,1:2],offer(site[:,:2],depth),offer(proj[:,:2],depth),
   base[:,2:3],offer(site[:,2:4],far),offer(proj[:,2:3],far),
   base[:,3:4],offer(site[:,4:7],regular),offer(proj[:,3:4],regular),base]))

def survey(tagged,frequency,**inputs):
 q=facts(**inputs)
 g=context(q,tagged)
 base=signs(q,'sign')
 for mode,direction in [('raw',0),('rare',-1),('usual',1),('heavy',3)]:
  d=candidates(q,g,tagged,frequency,direction)
  for style in ('equal','sign','guard','all','protect','rapid','yield'):
   yield mode+'_'+style,merge(d,base,style)
  if mode=='usual':
   for style in ('core','unsupported','only_site','only_projected','projected'):
    yield mode+'_'+style,merge(d,base,style)
   yield 'usual_nosign',merge(d,q['combined'])
if __name__=='__main__':
 from rank_spatial_eval18 import explore
 explore(survey,'frequency')
