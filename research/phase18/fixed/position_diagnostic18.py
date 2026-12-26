"""Retain strict slot-order proof and diagnose earlier-candidate ties.

This supplementary replay neither sorts nor changes a single prediction.
It preserves the strict 72-slot test, independently records all displayed
top tens and inner states even if the slot order changes, and aligns target
identities only when reporting differences in their internal features. It
never aligns a displayed rank or alters a model input.
"""
from bench import *
from types import SimpleNamespace
import copy
from position_check18 import fixture,arguments,compare,checked,OriginalCandidate,PANEL0_SHA,DATA,CASE
from recognition18 import VIEWS
import torch
RAW=('leader','prior','leaderpos','priorpos','core','first','sort','source')
def trace(ctx,graph,text):
 batch=ctx.batch
 ids=ctx.slate.ids
 assert ids.shape==(len(graph),72)and np.array_equal(ids[:,:32],batch.core)
 rows=batch.chosen
 # Re-execute the upstream candidate order exactly from the first two
 # source scores. The row-wise order deliberately uses stable ties.
 raw={k:batch.raw[k][rows]for k in RAW}
 raw['input_position']=rows-np.searchsorted(batch.q,np.arange(len(graph)))[:,None]
 for i in range(len(graph)):
  where=np.flatnonzero(batch.q==i)
  def rank(x):return np.argsort(np.argsort(-x,kind='stable'),kind='stable')
  l=rank(batch.raw['leader'][where]);p=rank(batch.raw['prior'][where])
  np.testing.assert_array_equal(l,batch.raw['leaderpos'][where])
  np.testing.assert_array_equal(p,batch.raw['priorpos'][where])
  score=-(np.minimum(l,p).astype('f')+.125*np.log1p(l.astype('f')+p.astype('i2')))
  np.testing.assert_array_equal(score,batch.raw['core'][where])
  np.testing.assert_array_equal(where[np.argsort(-score,kind='stable')[:32]],rows[i])
 return dict(graph=graph,text=text,raw=raw,stage=dict(primary_entry=ctx.entry,primary_order=ctx.priority,primary_utility=ctx.challenge))
class DecisionObserver:
 def __init__(self,model):self.model=model;self.output=None
 def __getattr__(self,name):return getattr(self.model,name)
 def finish(self,**values):
  self.output=self.model.finish(**values)
  return self.output
class ChemistryObserver:
 def __init__(self,chemistry):self.chemistry=chemistry
 def slate(self,slate,neighbours,**kw):
  self.neighbours=neighbours
  self.decision=DecisionObserver(self.chemistry.slate(slate,neighbours,**kw))
  return self.decision
class EngineObserver:
 def __init__(self,engine):self.engine=engine
 def apply(self,strings,ctx,graph,text,votes,**kwargs):
  probe=trace(ctx,graph,text)
  # The externally owned predictor and experiment remain untouched.
  duplicate=copy.copy(self.engine)
  duplicate.chemistry=observer=ChemistryObserver(duplicate.chemistry)
  res=duplicate.apply(strings,ctx,graph,text,votes,**kwargs)
  chemistry=observer.decision
  assert observer.neighbours is not None and chemistry.output is not None
  np.testing.assert_array_equal(chemistry.output['reviewed'],res.orders['chemistry'])
  probe['outputs']={'recognition_'+k:x for k,x in chemistry.output.items()}
  probe['neighbors']={key:observer.neighbours.banks[key].ids for key in VIEWS}
  probe['stage'].update(chemical_entry=chemistry.entry,chemical_order=chemistry.priority,
     chemical_utility=chemistry.challenge,chemical_signal=res.chemical_signal,structural_signal=res.structural_signal)
  res.probe=probe
  return res
def observe(stage,smiles,progress):
 # The normal OriginalCandidate.predict and Candidate.apply execute once.
 proxy=copy.copy(stage);proxy.engine=EngineObserver(stage.engine)
 result=proxy.predict(smiles,include_control=True,progress=progress)
 result.probe['outputs'].update({k:getattr(result,k)for k in ('legacy','review','admitted','before_review')})
 result.probe['outputs'].update(result.orders)
 return result
def stats(x,y):
 assert x.shape==y.shape and np.isfinite(x).all()and np.isfinite(y).all()
 diff=np.abs(x.astype('d')-y.astype('d'))
 return dict(elements=int(x.size),changed=int(np.count_nonzero(diff)),maximum=float(diff.max(initial=0.)),
    q90=float(np.quantile(diff,.90))if len(diff)else None)
def by_id(old,new,h0,h1):
 keep=old[:,:,None]==new[:,None,:]
 i,j=np.where((old>=0)&keep.any(2));pos=keep[i,j].argmax(1)
 np.testing.assert_array_equal(old[i,j],new[i,pos])
 return {k:stats(v[i,j],h1[k][i,pos])for k,v in h0.items()}
def agreement(x,y):
 return dict(exact=bool(np.array_equal(x,y)),positions=int(x.size),changed=int((x!=y).sum()),
   different_sets=int(np.sum(np.any(np.sort(x,axis=1)!=np.sort(y,axis=1),axis=1))))
def diagnostic(original,other,idx,rows):
 r=original.probe;s=other.probe
 old=original.original_slots[idx];new=other.original_slots
 slots=agreement(old,new)
 altered=[]
 for i,j in zip(*np.where(old!=new)):
  target=int(old[i,j]);loc=np.flatnonzero(new[i]==target)
  pos=int(loc[0])if len(loc)==1 else None
  item=dict(fixture=int(idx[i]),original=int(rows[idx[i]]),target=target,
    original_rank=int(j+1),new_rank=None if pos is None else pos+1,
    replacement=int(new[i,j]),incoming_rank=int(i+1))
  if j<32 and pos is not None and pos<32:
   def single(raw,row,col):return {k:float(x[row,col])for k,x in raw.items()}
   item.update(before=single(r['raw'],idx[i],j),after=single(s['raw'],i,pos))
  altered.append(item)
 outputs={k:agreement(v[idx],s['outputs'][k])for k,v in r['outputs'].items()}
 strict=all(item['exact']for item in outputs.values())
 same=bool(np.array_equal(original.packed[idx],other.packed));status=bool(np.array_equal(original.status[idx],other.status))
 return dict(rows=len(idx),slots=slots,slot_changes=altered,outputs=outputs,packed_equal=same,geometry_status_equal=status,
    displayed_and_intermediate_tens_exact=strict,
    strict_all_ranks=bool(strict and same and status and slots['exact']),
    same_candidates_and_all_tens=bool(strict and same and status and slots['different_sets']==0),
    embeddings={k:stats(r[k][idx],s[k])for k in ('graph','text')},
    preexisting_core_by_id=by_id(old[:,:32],new[:,:32],{k:x[idx]for k,x in r['raw'].items()},s['raw']),
    signals_by_id=by_id(old,new,{k:x[idx]for k,x in r['stage'].items()},s['stage']),
    donor_orders={k:agreement(v[idx],s['neighbors'][k])for k,v in r['neighbors'].items()},
    memory=agreement(original.memory.ids[idx],other.memory.ids))
def run():
 assert ON_CX3
 from frozen18 import predictor_init,replay
 started=time.time();torch.set_num_threads(THREADS)
 def step(name):log(name,round(time.time()-started,1))
 ex=fixture();cfg=arguments();idx=checked(Path(os.environ['LAST'])/'checkpoint/fold0/panels.json',PANEL0_SHA)
 pred=predictor_init();old=replay(pred)
 assert old and all(v['identical_ids']and v['identical_dose']for v in old)
 strings=ex['smiles'].tolist();primary=pred._score(strings)
 pred.with_refinement(idx,DATA/'development.npz',DATA/'measured.npy',rerank=True)
 secondary=pred._score(strings);step('unmodified predictor and review')
 stage=OriginalCandidate(pred,**cfg)
 full=observe(stage,strings,step)
 np.testing.assert_array_equal(full.packed,ex['packed'])
 np.testing.assert_array_equal(full.legacy,primary.ids);np.testing.assert_array_equal(full.review,secondary.ids)
 comparison=compare(ex,full)
 log('archive and live comparison',comparison)
 assert int(ex['rows'][14])==270
 info={};files=[]
 for label,which in [('reversed',np.arange(len(strings))[::-1]),('affected_single',np.array([14])),('single',np.array([0]))]:
  current=observe(stage,[strings[i]for i in which],step)
  obj=diagnostic(full,current,which,ex['rows'])
  file=REPORT/f'position_diagnostic_{label}.json';jwrite(file,obj);files.append(file)
  info[label]={k:obj[k]for k in ('strict_all_ranks','displayed_and_intermediate_tens_exact','same_candidates_and_all_tens','slots','slot_changes','embeddings','outputs')}
  log('position contrasts',label,info[label])
 out=OUT/'spatial/position_diagnostic.npz'
 put(out,rows=ex['rows'],native=full.original_slots,**full.probe['outputs'])
 code=('position_diagnostic18','position_live18','position_check18','position_memory18','position_columns18','position_assemble18',
       'recognition_live18','recognition_search18','recognition18','live18','live_inputs18','spatial_role18','rank_functions18','admit')
 ok=all(v['same_candidates_and_all_tens']for v in info.values())
 strict=all(v['strict_all_ranks']for v in info.values())
 done('position_diagnostic',[out,*files],case=CASE,checks=info,archive=comparison,legacy_fixture=old,seconds=time.time()-started,
      spatial=cfg['spatial_digest'],memory=cfg['memory_digest'],source={v:sha(HERE/(v+'.py'))for v in code},
      strict_slot_and_output_order=strict,same_candidates_and_all_tens=ok,standalone_legacy_and_review=True,
      note='Additional diagnostic. The separate strict upstream order check remains authoritative. All ten-place orders compared position by position. Target alignment confined to internal numerical diagnostics.')
 if not ok:raise AssertionError('One or more 72-member sets or ten-place orders changed. See complete diagnostic report.')
 log('diagnostic complete',ok,strict)
if __name__=='__main__':run()
