"""Pure rank allocation over an eligible query library and explicit voter rows."""
import numpy as np
import joint_lineage18 as lineage
import joint_context18 as series
import joint_context_vote18 as move
from joint_panel_decision18 import forecast
from joint_panel_policy18 import need
from joint_panel_response18 import orders
import joint_panel_evidence18 as ep
from joint_sign18 import ablate,rescue
from joint_profile18 import POLICIES as SIGN,decide,regime
from joint_broad_identity18 import canonical
from first_ballot18 import views as ballot
SURE=('correct','resolve','locked','inside','agreement',*SIGN,'sparse_signed_reorder','sparse_joint_sign','sparse_tail_swap')
EARLY=('proof','broad','low_confidence','broad_spare')
MODES=SURE+EARLY
def prior(offers,model):
 top,_=ballot(offers)
 solo,values=model.solo(offers)
 return dict(views=offers,ballot=top,solo=solo,margin=values)
def direct(fit,bank,reference,peers,similarity,known,sure):
 n=len(sure)
 result={};signals={}
 for j in range(0,n,384):
  ix=slice(j,j+384)
  cols,x=ep.assemble(bank,ix,peers[ix],similarity[ix],reference=reference)
  raw=fit.score(cols,x);ids=bank['ids'][ix]
  y,g=orders(ids,raw)
  for k,v in y.items():result.setdefault(k,np.empty((n,12),'i4'))[ix]=v
  result.setdefault('joint_gate',np.empty((n,5),'f'))[ix]=g['joint']
  h={k:raw[k]for k in ('credit','activity','isolated','without')}
  # Density keeps true edge weights but deliberately masks every donor
  # target. Identity-preserving zero-sentinel indices permit a fixed past
  # library larger than the current scoring batch.
  selected=np.arange(n,dtype='i4')[ix]
  fake=np.where(peers[ix]>=0,0,-1).astype('i4')
  nulls=ablate(fit,bank,selected,fake,similarity[ix])
  h.update(density=nulls['density']['activity'],zero=nulls['zero']['activity'])
  for k,v in h.items():signals.setdefault(k,np.empty((n,112),'f'))[ix]=v
 return result,signals
def allocations(known,sure,early,own,source,peer,similarity,direct,heads,*,external=False):
 n=len(sure)
 trusted=((peer>=0)&(similarity>.33)).any(1)
 active=np.flatnonzero(trusted)
 first,second=own['ballot'],own['solo']
 a=forecast(sure,early,known,direct,first,second,peer,similarity)
 decisions={k:a[k]for k in ('correct','resolve','locked','proof','broad','low_confidence')}
 # Reconsider supported positions only in the presence of usable peers.
 for j in range(0,n,576):
  sl=slice(j,j+576)
  arm=dict(actual=dict(activity=heads['activity'][sl],credit=heads['credit'][sl]),
           local=dict(activity=heads['isolated'][sl],credit=heads['without'][sl]),
           density=dict(activity=heads['density'][sl]),zero=dict(activity=heads['zero'][sl]))
  accepted=rescue(known,a['correct'][sl],own['offer']['ids'][sl],arm)
  accepted=decide(accepted,peer[sl],similarity[sl])
  for k,x in accepted.items():decisions.setdefault(k,np.empty((n,10),'i4'))[sl]=x
 for k in ('inside','agreement','broad_spare'):decisions[k]=a['broad'if k=='broad_spare'else'correct'].copy()
 reps,groups,_=canonical(*source['entries'][1:])
 trace=dict(index=active,representatives=len(reps),regime=regime(peer,similarity))
 if len(active):
  shadow=np.full(len(active),-1,'i4')if external else groups[active]
  rev=np.full(len(groups),-1,'i4');rev[reps]=np.arange(len(reps))
  near=np.where(peer[active]>=0,rev[peer[active]],-1)
  need(np.array_equal(near<0,peer[active]<0),'Expected deduplicated voters')
  sim=similarity[active]
  base=source['positions'][reps]
  args=(base[:,0],base[:,1],source['ballot'][reps],source['solo'][reps],known,None)
  ledger=lineage.history(*args,control='exact')
  roles=lineage.predict(ledger,a['correct'][active],a['broad'][active],early[active],first[active],second[active],
                         direct['joint_gate'][active],near,sim,shadow,batch=64)
  del ledger
  anchors=dict(correct=a['correct'][active],broad=a['broad'][active],first=first[active],
       exact_rank=roles['rank'],exact_visible=roles['visible'],exact_preserve=roles['preserve'])
  pool=series.reduce_bank(source['views'][reps],known)
  q=series.reduce_bank(own['views'][active],known)
  v,z=series.predict(q,series.reference(pool),near,sim,shadow,batch=32)
  rank=move.place(known,anchors,v,z,np.ones(len(active),bool))
  for k in ('inside','agreement','broad_spare'):decisions[k][active]=rank[k]
  trace.update(rate=v['rate'][:,0],corroboration=z['rate'][:,6].astype('i4'))
 for k in MODES:
  x=decisions[k];fallback=early if k in EARLY else sure
  need(np.array_equal(x[~trusted],fallback[~trusted]),'No-peer fallback '+k)
  need(x.shape==(n,10)and x.min()>=0 and x.max()<len(known)and (np.diff(np.sort(x,axis=1),axis=1)>0).all(),'Final slate '+k)
 for k,v in (('inside','correct'),('agreement','correct'),('broad_spare','broad')):
  mask=known[decisions[v]]
  need(np.array_equal(decisions[k][mask],decisions[v][mask])and np.array_equal(mask,known[decisions[k]]),'Locked supported positions')
 return decisions,trace

