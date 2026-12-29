"""Value of one unfamiliar nomination versus delaying a supported call.

Input orders are independent outputs on one common query. Each calibrated
rule fixes a complete interleaving and may choose a weaker response risk.
"""
from rank_value_policy18 import *
def positive(a):return np.maximum(a,0.)
def score_surface(orders,v,q,risk,candidates):
 h=coherence(candidates);c=v['confidence']
 early=candidates['early'][0];emp=candidates['empirical'][0]
 early_top=early[:,:1]
 secure=risk[orders['sure'][:,0]]
 a=orders['minimal_first'][:,0]
 direct=v['refine'][:,0]
 same=(a==emp[:,0])
 supported=risk[orders['empirical_first'][:,0]]
 align=(q['shared'][:,:3]==early_top).any(1)
 site=(q['standard'][:,:3]==early_top).any(1)
 history=(q['time_conditional'][:,:3]==early_top).any(1)
 lead=(a==orders['sure'][:,0])&risk[a]
 multi=site.astype('f')+history+align
 total=(h*.46+.42*same+.4*supported+.78*lead+.36*multi-.63)
 # A confident direct proposal can protect the first position. The
 # actual remaining displacements are decided separately.
 return dict(secure=secure,same=same,site=site,history=history,align=align,agree=lead,
   familiar=direct==a,scores=total,cover=support(c),count=multi,direct=c)
def lead_queue(x,mode,t):
 early=x['early'][0];emp=x['empirical'][0]
 if mode=='early':return early
 if mode=='alternate':return np.where((t['site']|t['align']|t['history'])[:,None],early,x['committee'][0])
 if mode=='committee':return x['committee'][0]
 if mode=='empirical':return emp
 raise KeyError(mode)
def displacement(t,prior,setting,orientation):
 """Create ten distinct positions through marginal response utility.

 Later positions get a separate budget from the leader because moving a
 high-confidence direct hit from first to second is unusually costly.
 """
 c=t['direct'];support=t['cover'];s=t['scores']
 peak=t['secure'];agree=t['agree']
 standard=.32*support+.68*prior+.53*s+setting
 if orientation=='service':standard=support+.54*s+setting
 if orientation=='lone':standard=prior+setting
 if orientation=='response':standard=.65*support+.35*prior+.85*s+setting
 # The cost curve is steepest at the head of the direct ranking. It
 # levels off at later positions unless a supported series is strong.
 decay=.84+.52*positive(np.tanh(.85*c))
 k=np.arange(1,11,dtype='f')[None]
 p=standard[:,None]-(1.10+.37*decay[:,None])*np.log(k)
 direct=-(1.53+.20*np.tanh(.72-c[:,None]))*np.log(k)
 # The fallback is evidence-driven, based on shared agreement between
 # the aligned and preserved placements, without knowledge of which
 # historical class, if any, is observed on the input compound.
 known=agree if orientation=='weak'else peak
 if orientation!='lone':
  p[:,0]=np.where(known,np.maximum(p[:,0],.025),p[:,0])
  # Avoid complete collapse of the other branch in exploratory regimes.
  p[:,1:]=np.minimum(p[:,1:],.5*p[:,:1]-.54)
  p[:,2:]=np.minimum(p[:,2:],-.025)
 # Tie resolution favours existing calls. No protein name is a feature.
 ix=np.argsort(-np.column_stack((direct,p)),axis=1,kind='stable')[:,:10]
 return ix>=10
def assign(routes,v,q,risk,candidates,evidence):
 data=score_surface(routes,v,q,risk,candidates)
 base=v['refine'];head=candidates['early'][0]
 for tag,prior in evidence.items():
  modes=['standard']
  if tag=='baseline':modes=['service','response']
  if tag in ('blend','native','series','tree'):modes+=['weak','lone','response']
  for style in modes:
   for step in (-.85,-.40,0.,.40,.85):
    suffix=str(int(round(step*100)))
    label=tag+'_'+style+'_'+suffix
    mask=displacement(data,prior,step,style)
    yield label,allocate(base,head,mask)
    if style in ('service','standard')and step in (-.4,0.,.4):
     if tag in ('baseline','blend','tree','series'):
      yield label+'_selective',allocate(v['sparing'],head,mask)
      yield label+'_ballot',allocate(base,candidates['committee'][0],mask)
      yield label+'_alternate',allocate(base,lead_queue(candidates,'alternate',data),mask)
 # Fixed-membership sensitivity isolates a better order from a change
 # in available and displaced targets.
 for ref in ('minimal_first','sure','shield'):
  b=routes[ref];oldmask=risk[b];first=role(b,risk,10)
  need=oldmask.sum(1)
  for kind,prior in evidence.items():
   if kind not in ('baseline','series','blend','tree'):continue
   trial=displacement(data,prior,0.,'standard')
   # Select the required number of unfamiliar places in their original
   # order of preference. Then insert the supported and unfamiliar
   # queues in the original relative order, without copying extra items.
   z=np.zeros_like(trial);ix2=np.arange(len(b))[:,None]
   # A missing place is added as late as possible.
   pos=np.arange(10)[None]
   score=np.where(trial,22-pos,pos)
   picks=np.argsort(-score,axis=1,kind='stable')
   z[ix2,picks]=pos<need[:,None]
   out=allocate(role(b,~risk,10),first,z)
   assert np.array_equal(np.sort(b,1),np.sort(out,1))
   yield 'preserve_'+kind+'_'+ref,out
