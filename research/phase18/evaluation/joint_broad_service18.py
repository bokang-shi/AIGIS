"""Optional Joint Prediction for a supplied library, using frozen broad choices.

No labels, reporting dates, source cohorts, or candidate-level bindings
enter the callable API. Eligibility belongs to the upstream predictor.
All chemistry, including the reference side of a forward call, is supplied
explicitly. No query changes another query's Independent Prediction.
"""
from pathlib import Path
import hashlib
import numpy as np
from scipy.sparse import csr_matrix
from joint_broad_identity18 import canonical,fingerprint,need
N=20429
HISTORY='61d5ab3a45660bd8fd17b13b8808de6b9bb761d5b24bea791616c634fed9bd44'
FIELDS=('broad_sure','aligned_minimal_first','aligned_shield','aligned_empirical_first','aligned_screen_explicit','selective_sure')
BASES=FIELDS[:3]
STRATEGIES=('rank','fixed','known','unknown','protect','agreement','response','admit','selective','priority','frequency','bridge')
PORTFOLIO=('committee','borda','replace','conserve','risk','scarcity','advocate','locked','anchor',
     'self_only','member_only','dual','council','dual_order','dual_agree','dual_review','dual_exposure','dual_scope')
STRATEGIES+=PORTFOLIO
CHEM=.33
DEPTH=12

def rarity(path):
 """Immutable 2023 historical incidence. Never estimated from challenge rows."""
 with Path(path).open('rb')as f:
  need(hashlib.file_digest(f,'sha256').hexdigest()==HISTORY,'Unexpected historical reference')
  f.seek(0)
  with np.load(f,allow_pickle=False)as d:
   known=d['known'];counts=d['site_counts'].sum(0)+d['cover_standard_counts'].sum(0)
 need(known.shape==counts.shape==(N,)and known.dtype==bool,'Support reference')
 # Count density relative to the unobserved uniform rate in two sets of
 # 32 ranked positions. Keep the prior bounded even for pervasive nominees.
 prior=np.log((counts+64.)/(64.+counts.sum()/(~known).sum()))
 return known,np.where(known,0.,np.tanh(prior/2.)).astype('f')
def pack(alternatives,known):
 need(np.shape(known)==(N,)and np.asarray(known).dtype==bool,'Missing role visibility')
 fields=[]
 for k in FIELDS:
  x=np.asarray(alternatives[k])
  need(x.ndim==2 and x.shape[1]==10 and len(x)and x.dtype.kind in 'iu'and x.min()>=0 and x.max()<N,'Invalid independent orders')
  need((np.diff(np.sort(x.astype('i4'),axis=1),axis=1)>0).all(),'Duplicate independent prediction')
  fields.append(x.astype('i4',copy=False))
 z=np.stack(fields,axis=1)
 need(np.array_equal(known[z[:,0]],known[z[:,5]]),'Direct selectivity comparison changed role positions')
 return z

def search(fp,raw,neutral,*,external=None):
 """Exact Tanimoto. For a past library, group it without inspecting future rows."""
 bits,sig=fingerprint(fp);raw=np.asarray(raw);neutral=np.asarray(neutral)
 if external is None:
  rep,group,_=canonical(fp,raw,neutral)
  rb=bits[rep];active=np.ones(len(bits),bool);ignore=group
 else:
  pack0,first,second=external
  # Earlier grouping, representative choice and membership cannot depend
  # on a later library's composition, even through alias transitivity.
  rep,_,_=canonical(pack0,first,second)
  previous,ref_sig=fingerprint(pack0);rb=previous[rep]
  need(raw.shape==neutral.shape==(len(fp),)and raw.dtype.kind in 'US'and neutral.dtype.kind in 'US','Query identities')
  need((np.char.str_len(raw.astype('U'))==14).all()and(np.char.str_len(neutral.astype('U'))==14).all(),'Query aliases')
  alias=np.r_[np.asarray(first).astype('U'),np.asarray(second).astype('U')]
  active=~np.isin(raw.astype('U'),alias)&~np.isin(neutral.astype('U'),alias)&~np.isin(sig,ref_sig)
  ignore=None
 k=min(DEPTH,len(rep)-(ignore is not None))
 ids=np.full((len(bits),DEPTH),-1,'i4');sims=np.zeros(ids.shape,'f')
 if k<=0 or not active.any():return ids,sims
 ref=csr_matrix(np.unpackbits(rb,axis=1),dtype='f')
 cnt=ref.getnnz(1).astype('f');transpose=ref.T.tocsr()
 ix=np.flatnonzero(active)
 width=max(1,min(256,1_000_000//len(rep)))
 for j in range(0,len(ix),width):
  rows=ix[j:j+width]
  q=csr_matrix(np.unpackbits(bits[rows],axis=1),dtype='f')
  inter=(q@transpose).toarray()
  score=inter/(cnt[None,:]+q.getnnz(1).astype('f')[:,None]-inter).clip(min=1.)
  if ignore is not None:score[np.arange(len(rows)),ignore[rows]]=-1.
  order=np.argsort(-score,axis=1,kind='stable')[:,:k]
  ids[rows,:k]=rep[order]
  sims[rows,:k]=np.take_along_axis(score,order,axis=1)
 return ids,sims

def take(x,ix):return np.take_along_axis(x,ix,axis=1)
def order_for(scores,allowed,width=10):
 return np.argsort(-np.where(allowed,scores,-1.e6),axis=1,kind='stable')[:,:width]
def weave(d,u,positions):
 return np.where(positions,take(d,positions.cumsum(1).clip(1,10)-1),
                 take(u,(~positions).cumsum(1).clip(1,10)-1))
def compress(own,library,peers,sim):
 """Sparse per-query response fields over the supplied prediction union."""
 n=len(own)
 good=(peers>=0)&(sim>CHEM);v=np.where(good,sim,0.)
 # Radius equals the molecular input's radius-two Tanimoto neighbourhood.
 # Magnitude and multiplicity both matter. Unsupported slots are not labels.
 w=(np.maximum(v-CHEM,0.)/.32)**2
 total=w.sum(1)
 rn=w/np.maximum(total,1.e-7)[:,None]
 confidence=np.minimum(1.,np.sqrt(total/1.8))
 size=(total**2)/np.maximum((w*w).sum(1),1.e-8)
 # Build one compact target index shared by the six evidence fields.
 p=peers.clip(0)
 joined=np.concatenate((own[:,None],library[p]),axis=1)
 joined[:,1:]=np.where(good[:,:,None,None],joined[:,1:],own[:,None,:,:])
 keys=joined+np.arange(n,dtype='i4')[:,None,None,None]*N
 labels,inv=np.unique(keys.ravel(),return_inverse=True)
 group=labels//N;length=np.bincount(group,minlength=n)
 width=int(length.max());rows=np.arange(n,dtype='i4')[:,None]
 starts=np.cumsum(np.r_[0,length[:-1]])
 slot=np.arange(len(labels))-starts[group]
 ids=np.full((n,width),-1,'i4')
 ids[group,slot]=labels%N
 mapping=slot[inv.reshape(joined.shape)]
 lin=(np.arange(n,dtype='i4')[:,None,None,None]*width+mapping).astype('i4')
 local=lin[:,0];peer=lin[:,1:]
 profile=(1./np.arange(1,11,dtype='f')**.70)
 mix=np.array([.22,.22,.16,.16,.12,.12],'f')[:,None]*profile[None,:]
 def collect(idx,weights):
  return np.bincount(idx.ravel(),weights=np.broadcast_to(weights,idx.shape).ravel(),minlength=n*width).reshape(n,width).astype('f')
 agreement=collect(local,mix[None])
 combined=collect(peer,rn[:,:,None,None]*mix[None,None])
 # Contrast two rankings built on the same direct slate. The difference
 # is a warning about model disagreement, not evidence of observed weakness.
 selective=collect(peer[:,:,5],rn[:,:,None]*profile)-collect(peer[:,:,0],rn[:,:,None]*profile)
 head=collect(peer[:,:,:5,0],rn[:,:,None]*.20)
 diversity=collect(peer[:,:,0,:3],good[:,:,None].astype('f'))
 lead=collect(peer[:,:,1,:3],good[:,:,None].astype('f'))
 stringent=collect(peer[:,:,0],rn[:,:,None])
 confirm=collect(peer[:,:,4],rn[:,:,None])
 director=collect(peer[:,:,0,0],rn)
 transfer=collect(peer[:,:,1,0],rn)
 return dict(ids=ids,own=mapping[:,0],peer=peer,w=rn,agreement=agreement,combined=combined,director=director,transfer=transfer,stringent=stringent,confirm=confirm,
    selective=selective,head=head,count=np.maximum(lead,diversity),confidence=confidence,effective=size,local=local)
def score(fields,known,base,strategies,prior=None,explain=False):
 x=fields;ids=x['ids'];n,width=ids.shape;visible=ids>=0
 index=np.arange(n)[:,None]
 direct=known[ids];g=FIELDS.index(base);original=x['own'][:,g]
 positions=take(direct,original)
 anchors=np.zeros_like(ids,dtype='f')
 anchors[index,original]=1./(np.arange(1,11,dtype='f')**.69)
 nominated=anchors>0
 strength=x['confidence'][:,None]
 gain=x['combined'];crowd=x['head']
 # A high response preference must be corroborated by another molecule.
 repeated=(x['count']>=2)&(x['effective'][:,None]>=1.32)
 accepted=(gain>.10)&(repeated|(strength>.96))
 peers=x['combined']+.18*crowd
 candidates=visible&(nominated|accepted)
 penalty=np.minimum(x['selective'],0.)
 prior_cost=(0. if prior is None else prior[ids])
 shared=anchors+.24*strength*x['agreement']+.87*strength*peers
 weak=.48*strength*penalty
 out={};hints={}
 for mode in strategies:
  value=shared;mask=candidates;slots=positions
  if mode=='rank':
   mask=nominated
   value=anchors+.93*strength*peers
  if mode=='fixed':
   mask=nominated
  if mode in ('known','unknown'):
   use=direct if mode=='known'else ~direct
   value=np.where(use,shared,anchors)
   mask=visible&(nominated|(use&accepted))
  if mode=='protect':
   value=shared+np.where(nominated&direct,3.,0.)
  if mode in ('admit','priority','response','selective','frequency','bridge','locked'):
   value=shared+(weak if mode in ('response','selective','frequency','bridge')else 0.)
  if mode=='frequency':
   need(prior is not None,'The historical frequency control needs a frozen reference')
   value=value-.22*strength*prior_cost
  if mode in ('bridge','locked'):
   # Require two high-confidence peers and independent agreement in a
   # second view for a first-position role change.
   value=value+.55*strength*crowd
   mask=nominated if mode=='locked'else visible&(nominated|(accepted&repeated))
  if mode in PORTFOLIO and mode!='locked':
   ballot=peers+.55*crowd
   endorsement=x['agreement']+.20*np.minimum(x['selective'],0.)
   proposal=(.82*ballot+.17*endorsement+.45*penalty)
   if mode=='committee':value=shared+.55*strength*crowd+weak
   if mode=='borda':value=anchors+.99*strength*gain
   if mode in ('replace','conserve','risk','scarcity','dual','council','advocate')or mode.startswith('dual_'):
    value=(1.-.52*strength)*anchors+1.08*strength*proposal
   if mode=='conserve':
    mask=nominated
   if mode=='risk':
    value+=strength*(.55*x['selective']-.16*direct*(penalty<0))
   if mode=='scarcity':
    need(prior is not None,'Missing historical incidence')
    value-=strength*.34*prior_cost
   if mode=='anchor':
    value=(1.-.29*strength)*anchors+strength*(.71*ballot+.28*endorsement+weak)
    mask=nominated|((x['count']>=3)&accepted&visible)
   if mode=='self_only':
    # Negative control. A static independent ensemble on this query, with
    # no identity addition. This can be called for all rows using self_vote.
    value=.48*anchors+.82*x['agreement']
    mask=nominated
   if mode=='member_only':
    value=anchors+.93*strength*peers
    mask=nominated
   if mode in ('advocate','dual','council')or mode.startswith('dual_'):
    # Competing leaders from a strong supported and an early transfer view.
    # A consensus across views is more persuasive than the individual winner.
    support=x['director'];early=x['transfer']
    peak=np.maximum(support,early)
    repeated_leader=np.minimum(support,early)
    if mode=='advocate':
     value+=strength*(.5*peak+.4*repeated_leader)
    if mode=='dual'or mode.startswith('dual_'):
     value+=strength*(.47*np.where(direct,support,early)+.23*repeated_leader)
     if mode=='dual_order':mask=nominated
     if mode=='dual_agree':
      mask=nominated|(accepted&visible&((x['stringent']>.50)|direct))
     if mode=='dual_review':
      # Transfer admission requires broad support. Order carries no
      # observed weak annotation or per-assay label.
      corroborated=(x['stringent']>.68)&(x['confirm']>.68)&repeated
      mask=nominated|(accepted&visible&(corroborated|direct))
     if mode=='dual_exposure':
      need(prior is not None,'Historical reference')
      mask=nominated|(accepted&visible&((prior_cost<.75)|direct))
     if mode=='dual_scope':
      ranked_direct=order_for(value,mask&direct)
      ranked_other=order_for(value,mask&~direct)
      matched=weave(ranked_direct,ranked_other,positions)
      mask=np.zeros_like(visible)
      mask[index,matched]=True
    if mode=='council':
     # A local majority can move a role, while close calls retain their
     # independent position. Concentration is estimated from peers only.
     quality=np.maximum(support.max(1),early.max(1))[:,None]
     blend=strength*quality
     value=(1.-.57*blend)*anchors+blend*(proposal+.55*peak)
   chosen=order_for(value,mask)
  else:
   d=order_for(value,mask&direct);u=order_for(value,mask&~direct)
   chosen=weave(d,u,slots)
  if mode in ('admit','selective','priority','bridge','locked'):
   # Reconsider the role of at most two positions. The direct transition
   # cost is higher than the unfamiliar transition cost.
   homes=take(value,chosen);seats=slots.copy()
   count=slots.sum(1)
   for flip in (()if mode=='locked'else(True,False)):
    other=u if flip else d
    w=10-count if flip else count
    j=other[np.arange(n),w.clip(max=9)]
    ok=(w<10)&mask[np.arange(n),j]&(direct[np.arange(n),j]!=flip)&repeated[np.arange(n),j]
    proposal=value[np.arange(n),j]
    pos=np.where(slots==flip,np.arange(10),-1).max(1)
    margin=.17 if flip else .08
    allow=ok&(pos>=3)&(proposal>homes[np.arange(n),pos]+margin)
    seats[np.flatnonzero(allow),pos[allow]]=~np.bool_(flip)
   chosen=weave(d,u,seats)
   rank=take(value,chosen)
   # Keep the hard budget and a modest rank cost for very deep insertions.
   if mode in ('priority','bridge','locked'):
    quality=rank+.14/np.arange(1.,11.)
    pick=np.argmax(quality,axis=1)
    best=chosen[np.arange(n),pick]
    approved=repeated[np.arange(n),best]&(crowd[np.arange(n),best]>.34)&(strength[:,0]>.40)
    if mode in ('bridge','locked'):approved&=x['agreement'][np.arange(n),best]>.18
    promote=np.where(approved,pick,0)
    seq=np.arange(10)[None,:]
    reorder=np.where(seq==0,promote[:,None],np.where(seq<=promote[:,None],seq-1,seq))
    chosen=take(chosen,reorder)
  result=take(ids,chosen)
  need((result>=0).all()and(np.diff(np.sort(result),axis=1)>0).all(),'Insufficient distinct candidates')
  out[mode]=result
  if explain:
   hints[mode]={k:take(v,chosen)for k,v in {
      'original_weight':anchors,'self_consensus':x['agreement'],'peer_consensus':x['combined'],
      'peer_head':crowd,'direct_leader':x['director'],'early_leader':x['transfer'],'peer_selectivity':x['selective'],'top3_support':x['count'],
      'decision_value':value,'direct':direct}.items()}
 return out,hints

def rerank(query,library,peers,similarity,known,*,baseline='broad_sure',strategies=('agreement',),
           prior=None,explain=False,batch=256):
 need(baseline in BASES and len(strategies)>0 and len(set(strategies))==len(strategies)and set(strategies)<=set(STRATEGIES),'Invalid ranking mode')
 n=len(query)
 need(n>0 and 1<=batch<=768 and peers.shape==similarity.shape==(n,DEPTH),'Peer shape')
 need(query.shape==(n,len(FIELDS),10)and library.ndim==3 and library.shape[1:]==query.shape[1:],'Independent fields')
 need(peers.dtype.kind=='i'and peers.min()>=-1 and peers.max()<len(library),'Peer identifiers')
 need(np.isfinite(similarity).all()and similarity.min()>=0 and similarity.max()<1,'Invalid similarities')
 if prior is not None:need(prior.shape==(N,)and np.isfinite(prior).all(),'Historical prior')
 original=query[:,FIELDS.index(baseline)]
 out={k:original.copy()for k in strategies}
 details={k:{}for k in strategies};details['row']={}
 if explain:
  details['row']=dict(peer_index=peers.copy(),similarity=similarity.copy(),
    trust=np.zeros(n,'f'),effective=np.zeros(n,'f'),weights=np.zeros_like(similarity))
 active=np.flatnonzero(((similarity>CHEM)&(peers>=0)).any(1))
 for offset in range(0,len(active),batch):
  q=active[offset:offset+batch]
  x=compress(query[q],library,peers[q],similarity[q])
  values,hints=score(x,known,baseline,strategies,prior,explain)
  for k,v in values.items():out[k][q]=v
  if explain:
   details['row']['effective'][q]=x['effective']
   details['row']['trust'][q]=x['confidence']
   details['row']['weights'][q]=x['w']
   for k,f in hints.items():
    for key,v in f.items():
     if key not in details[k]:details[k][key]=np.zeros((n,10),v.dtype)
     details[k][key][q]=v
 if explain:
  for k in strategies:
   info=details[k];result=out[k]
   for key in ('original_weight','self_consensus','peer_consensus','peer_head','direct_leader','early_leader',
        'stringent_votes','confirmed_votes','peer_selectivity','top3_support','decision_value'):
    if key not in info:info[key]=np.zeros((n,10),'f')
   info['direct']=known[result]
   info['changed']=result!=original
   info['new_identity']=~(result[:,:,None]==original[:,None,:]).any(2)
   idle=details['row']['trust']==0
   info['original_weight'][idle]=1./np.arange(1.,11.)**.69
   info['decision_value'][idle]=info['original_weight'][idle]
 return out,details
def predict(alternatives,packed,keys,neutral,known,*,baseline='broad_sure',strategy='agreement',prior=None,context=None):
 """Return one ten-member list per row and auditable evidence fields.

 Pass context=(earlier_alternatives,earlier_fp,earlier_keys,earlier_neutral)
 to use a fixed reference library with no mutual access among new queries.
 """
 query=pack(alternatives,known)
 library=query if context is None else pack(context[0],known)
 need(len(query)==len(packed)and(context is None or len(library)==len(context[1])),'Molecular batch integrity')
 peers,values=search(packed,keys,neutral,external=None if context is None else context[1:])
 results,details=rerank(query,library,peers,values,known,baseline=baseline,strategies=(strategy,),prior=prior,explain=True)
 return results[strategy],dict(**details['row'],**details[strategy])
def individual(alternatives,known,baseline='broad_sure'):
 """Independent control for self-ensemble weights without a library."""
 z=pack(alternatives,known)
 need(baseline in BASES,'Unsupported anchor')
 anchor=z[:,FIELDS.index(baseline)]
 n=len(anchor);votes=np.zeros((n,10),'f4')
 profile=1./np.arange(1,11,dtype='f')**.70
 for col,weight in enumerate((.22,.22,.16,.16,.12,.12)):
  overlap=anchor[:,:,None]==z[:,col,None,:]
  votes+=weight*(overlap*profile).sum(2)
 objective=.48/np.arange(1.,11.)**.69+.82*votes
 return take(anchor,np.argsort(-objective,axis=1,kind='stable'))

def records(cases,accessions,known):
 """Validate upstream structural and temporal eligibility and frozen allocation."""
 names=np.asarray(accessions)
 need(names.shape==(N,)and names.dtype.kind=='U','Reviewed accession vector')
 need(hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest()=='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec',
     'Reviewed accession order')
 inv={k:j for j,k in enumerate(names)}
 orders={k:[]for k in FIELDS}
 for row in cases:
  gate=row['structural_screen']
  need(gate.get('eligible')is True and gate.get('temporal_eligible')is True,'Upstream fallback must remain independent')
  available=row['allocation']['alternatives']
  for key in FIELDS:orders[key].append([inv[k]for k in available[key]])
 return {k:np.asarray(v,'i4')for k,v in orders.items()}

def predict_records(cases,accessions,known,packed,keys,neutral,*,baseline='broad_sure',strategy='dual',prior=None,context=None):
 """Produce a distinct Joint Prediction object without mutating input records.

 A separate past library, when used, has the tuple layout
 (cases, packed, keys, neutral). Current queries are never used as one
 another's peers in that mode. Reference row numbers are zero-based.
 """
 own=records(cases,accessions,known)
 history=None if context is None else (records(context[0],accessions,known),*context[1:])
 y,fields=predict(own,packed,keys,neutral,known,baseline=baseline,strategy=strategy,prior=prior,context=history)
 answer=[];acc=np.asarray(accessions);source=cases if context is None else context[0]
 diagnostic={'peer_index','similarity','weights','effective','trust'}
 for i,row in enumerate(y):
  peer=[]
  for j,v,w in zip(fields['peer_index'][i],fields['similarity'][i],fields['weights'][i]):
   if j<0 or w<=0:continue
   peer.append(dict(row=int(j),query_id=source[int(j)]['query_id'],tanimoto=float(v),weight=float(w)))
  labels=[]
  for j,g in enumerate(row):
   label={k:f[i,j].item()for k,f in fields.items()if k not in diagnostic}
   labels.append(dict(uniprot=str(acc[g]),rank=j+1,evidence=label))
  answer.append(dict(query_id=cases[i]['query_id'],mode='Joint Prediction',strategy=strategy,
     baseline=baseline,independent=acc[own[baseline][i]].tolist(),order=acc[row].tolist(),ranked=labels,
     library='reference'if context is not None else'supplied',effective_peers=float(fields['effective'][i]),
     trust=float(fields['trust'][i]),peers=peer))
 return answer
