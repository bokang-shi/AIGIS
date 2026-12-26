"""Matched nulls, fixed-query peer capacity and graph dependence diagnostics."""
from joint_broad_stats18 import *
from joint_broad_null18 import PLACEBO,BEGIN,REPEATS
from joint_broad_dose18 import COUNTS,COUNT_DIR,MODES_TEST
from rank_contrasts18 import attribution
from score18 import _pair_rank,_save as _path
import itertools
TOPICS=('membership','null_trials','null_summary','dose','robustness','targets')
def artifacts():
 contract=protocol()
 receipts={}
 maps=set()
 for mode in MODES_TEST:
  for p in range(REPEATS):
   note=PLACEBO/(mode+'_%02d.json'%p)
   card=load(note);chk=card['source']
   assert card['data']==sha(note.with_suffix('.npz'))
   assert chk['script']==sha(H/'joint_broad_null18.py')and chk['contract']==contract['schedule']
   assert card['permutation']['seed']==BEGIN+100*MODES.index(mode)+p
   key=card['permutation']['mapping']
   assert key not in maps;maps.add(key)
   receipts[note.relative_to(DEST).as_posix()]=sha(note)
  for k in COUNTS:
   note=COUNT_DIR/(mode+'_'+str(k)+'.json')
   card=load(note)
   assert card['data']==sha(note.with_suffix('.npz'))and card['script']==sha(H/'joint_broad_dose18.py')
   assert card['k']==k and card['contract']==contract['schedule']
   receipts[note.relative_to(DEST).as_posix()]=sha(note)
 return dict(proof=contract,script=sha(Path(__file__)),receipts=receipts)
def measured(a,cases):
 ids=np.arange(len(a.sources));rows=[];dose=[];averaged=[]
 for mode in MODES_TEST:
  p=pick(mode,CANDIDATES);orig=plain(a)
  captures={str(i):read(PLACEBO/(mode+'_%02d.npz'%i),*CANDIDATES)for i in range(REPEATS)}
  capacities={k:read(COUNT_DIR/(mode+'_'+str(k)+'.npz'),*CANDIDATES)for k in COUNTS}
  for name,r in cases.items():
   tags=(['identity']if mode=='mixed'else['new_scaffold','chronology'])
   if name=='offaxis'and mode=='mixed':tags+=['no_leader']
   if name=='offaxis'and mode=='forward':tags+=['strict_excluded']
   for tag in tags:
    true={z['method']:z for z in fast(r,tag,ids,{**p,**orig})}
    catalogs={k:fast(r,tag,ids,v)for k,v in captures.items()}
    for k,v in capacities.items():
     for z in fast(r,tag,ids,v):
      m=z['method'];baseline=true[reference(m)]
      z.update(library=mode,peer_limit=k,change=z['map10']-baseline['map10'],active_change=z['A']-baseline['A'],
             weak_change=z['W']-baseline['W'])
      if k in (0,12):
       expected=baseline if k==0 else true[m]
       for column in ('map10','recall','first','A','W'):assert z[column]==expected[column]
      dose.append(z)
    for k,v in catalogs.items():
     for z in v:
      m=z['method']
      rows.append(dict(library=mode,replicate=int(k),observed=true[m]['map10'],**z))
    for m in CANDIDATES:
     outcomes=[z for v in catalogs.values()for z in v if z['method']==m]
     vector=np.array([z['map10']for z in outcomes])
     current=true[m];baseline=true[reference(m)]
     averaged.append(dict(panel=name,scope=tag,library=mode,method=m,replicates=len(vector),
        positive=current['positive'],independent=baseline['map10'],joint=current['map10'],
        null_average=vector.mean(),null_median=np.median(vector),null_low=vector.min(),null_high=vector.max(),
        excess=current['map10']-vector.mean(),equal_or_better=int((vector>=current['map10']).sum()),
        paired_active=current['A'],paired_weak=current['W'],negative_average_active=np.mean([z['A']for z in outcomes]),
        negative_average_weak=np.mean([z['W']for z in outcomes])))
 return rows,averaged,dose

def robust(a,cases):
 ac=read(ROOT/'registry/full/axis.npz','acc')['acc']
 results=[];receivers=[];membership=[]
 for mode in ('mixed','source','disjoint','forward'):
  grouped,_,_=linked(a,mode);p=pick(mode,(*CANDIDATES,'sure_dual_order','early_dual_order'))
  refs=plain(a)
  for name,source in cases.items():
   s=source.s
   tags=['identity']if mode!='forward'else ['new_scaffold','chronology']
   if name=='offaxis'and mode=='mixed':tags+=['no_leader','hard_no_leader']
   for tag in tags:
    valid=source.scope[tag]
    q=source.reverse[s.q[valid]];t=s.t[valid];y=s.y[valid];pos=y==1
    assert (q>=0).all()
    active=np.unique(q[pos]);membership_q=np.unique(q)
    n=len(a.sources)
    code=grouped[active]
    _,component,counts=np.unique(code,return_inverse=True,return_counts=True)
    biggest=component.ravel()==counts.argmax()
    ranks={k:_pair_rank(v,q,t)for k,v in {**p,**refs}.items()}
    values={k:attribution(q,y,r,n)for k,r in ranks.items()}
    maps={k:np.bincount(q,weights=v,minlength=n)[active]for k,v in values.items()}
    for method,order in p.items():
     anchor=reference(method);former=refs[anchor];new=ranks[method];old=ranks[anchor]
     d=maps[method]-maps[anchor];lo,hi,_=paired_bounds(code,np.ones(len(active)),d[:,None])
     challenge=(new>0)&(old==0);forgone=(old>0)&(new==0)
     diff=values[method]-values[anchor]
     m=membership_q
     same=(np.sort(order[m],1)==np.sort(former[m],1)).all(1)
     repeat=(order[m]==former[m]).all(1)
     before=a.known[former[m]];after=a.known[order[m]]
     z=np.column_stack([(old>0)&pos,(new>0)&pos,(old>0)&~pos,(new>0)&~pos])
     observed=np.unique(t[pos])
     per_target=np.bincount(t,weights=diff,minlength=20429)
     concentration=np.abs(per_target)
     worst=concentration.argmax();other=~np.isin(active,q[(t==worst)&pos])
     common=dict(panel=name,scope=tag,method=method,library=mode)
     membership.append(dict(**common,queries=len(m),positive=len(active),same=int(repeat.sum()),
       order_only=int((same&~repeat).sum()),new_membership=int((~same).sum()),
       head=int((former[m,0]!=order[m,0]).sum()),head_to_familiar=int((~before[:,0]&after[:,0]).sum()),
       head_to_unfamiliar=int((before[:,0]&~after[:,0]).sum()),
       delta_slots=int(before.sum()-after.sum()),active_gained=int((challenge&pos).sum()),active_lost=int((forgone&pos).sum()),
       weak_gained=int((challenge&~pos).sum()),weak_lost=int((forgone&~pos).sum()),
       first_active=int(((new==1)&pos).sum()),first_weak=int(((new==1)&~pos).sum()),
       delta_first_active=int(((new==1)&pos).sum()-((old==1)&pos).sum()),
       delta_first_weak=int(((new==1)&~pos).sum()-((old==1)&~pos).sum())))
     results.append(dict(**common,positive=len(d),references=anchor,independent=maps[anchor].mean(),
       joint=maps[method].mean(),delta=d.mean(),groups=len(counts),largest=int(counts.max()),
       effective=float(counts.sum()**2/(counts.astype('d')**2).sum()),network_lo=float(lo[0]),network_hi=float(hi[0]),
       drop_largest=float(d[~biggest].mean())if not biggest.all()else None,lift_off_group=float(d[~biggest].sum()/len(d)),
       largest_target=ac[worst],without=other.sum(),without_delta=float(d[other].mean())if other.any()else None,
       targets=len(observed),target_improved=int((per_target>1.e-9).sum()),target_decreased=int((per_target< -1.e-9).sum())))
     if method in CANDIDATES:
      for protein in np.unique(t):
       ix=t==protein
       if not z[ix].any()and not pos[ix].any():continue
       num=z[ix].sum(0)
       receivers.append(dict(**common,protein=ac[protein],active=int(pos[ix].sum()),weak=int((~pos[ix]).sum()),
          base_active=int(num[0]),joint_active=int(num[1]),base_weak=int(num[2]),joint_weak=int(num[3]),
          active_delta=int(num[1]-num[0]),weak_delta=int(num[3]-num[2]),map_contribution=per_target[protein]/len(active)))
 return membership,results,receivers
def main():
 locked=artifacts()
 path=DESTINATION/'diagnostics.json'
 if path.exists():
  old=load(path)
  assert old['inputs']==locked
  for k,h in old['files'].items():assert sha(DESTINATION/k)==h
  return
 a=remote(materials());cases=cohorts(a)
 trials,controls,dose=measured(a,cases);print('controls',len(trials),len(dose),flush=True)
 movement,linked_results,proteins=robust(a,cases)
 outputs={}
 for key,entries in zip(TOPICS,(movement,trials,controls,dose,linked_results,proteins)):
  target=DESTINATION/(key+'.tsv');_path(target,entries);outputs[target.name]=sha(target)
 dump(path,dict(inputs=locked,files=outputs))
 print('verified',len(linked_results),len(proteins),sha(path))
if __name__=='__main__':
 main()
