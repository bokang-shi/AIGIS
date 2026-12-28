"""Assess sealed whole-slate forecasts on the previously studied supported development period."""
from dense_issue20 import *
import review_field20 as report
from review_field20 import PARENT,ENDPOINT,grade,table
ROOT=SHELF/'report'
def released():
 global cards
 meta,origin=read_meta()
 receipt=read(SHELF/'issuance.json')
 assert receipt['config']==stamp() and not receipt['outcomes_2025']
 assert receipt['original']==GUARDED and receipt['source']==io.sha(HERE/'dense_issue20.py')
 assert receipt['roster']==io.sig(meta.row[FIRST:])and receipt['commitments']==MIX
 cards=receipt['records']
 assert set(cards)==set(PLAN)|set(MIX) and set(receipt['fits'])=={str(v+1)for v in range(len(PACKS))}
 for k,h in receipt['fits'].items():io.verified(SHELF/f'pack_{k}.json',h)
 previous=read_prior(meta)
 choices={'reference__'+k:x for k,x in previous.items()}
 traces=[];nominees={};known=np.zeros(20429,bool);known[meta.targets]=True
 for arm,v in cards.items():
  io.verified(paths(arm),v['values'])
  traces.extend(v['training'].values())
  with np.load(paths(arm))as f:
   assert set(v['orders'])==set(f.files)-{'top256','forecast'}
   offered=f['top256'];assert offered.shape==(AFTER,256)
   assert known[offered].all()and (np.diff(np.sort(offered,axis=1),axis=1)>0).all()
   nominees[arm]=offered
   for name in v['orders']:
    ids=f[name];assert ids.shape==(AFTER,10)
    if name.startswith('integrated__'):
     old=previous['molecule_entry']
     keep=meta.exclude[FIRST:,None]|~known[old]
     io.equal(ids[keep],old[keep],'protected')
     io.equal(ids[:,0],old[:,0],'protected leader')
    else:assert known[ids].all()
    assert name not in choices
    choices[name]=ids
   io.equal(choices[arm],offered[:,:10],arm)
 assert len(traces)==len(PLAN)*len(SEEDS)==60
 c=cfg();c.output=HIST/'supported_a';c.models=OLDER/'models/transfer/supported_a'
 z=grade.evidence(c,PARENT)
 assert z.address==ENDPOINT and z.n==AFTER and len(z.contrasts)==1193
 io.equal(meta.groups[FIRST:],z.group,'component assignment')
 io.equal(meta.exclude[FIRST:],z.veto,'protected')
 return z,meta,choices,nominees,traces
def paired(j):return report.effect(*j)
def assess():
 global z
 z,m,orders,nominees,traces=released()
 report.z=z
 ROOT.mkdir(parents=True,exist_ok=True)
 table(ROOT/'training.tsv',traces)
 studies=report.studies={k:grade.score(z,v)for k,v in orders.items()}
 for key,v in {'base':.679884,'sequence':.682139,'calendar':.689108,'molecule_entry':.691868}.items():
  assert abs(studies['reference__'+key].summary['map']-v)<.00000061
 main=[];pairs=[];groups=[];ranks=[];common={}
 primary=[('full','chemical'),('positive_graph','positive'),('chemical','positive'),
          ('full','positive_graph'),('full','permuted'),('full','sham'),
          ('full','annotation'),('full','global'),('full','past'),('full','scrambled'),('segments','alternative')]
 idx=np.searchsorted(m.targets,z.t)
 io.equal(m.targets[idx],z.t,'target address')
 safe=~z.veto[z.q];a,w=z.contrasts[safe[z.contrasts[:,0]]].T
 for k,s in studies.items():
  integrated=k.startswith('integrated__')
  if integrated or k.startswith('reference__'):
   main.append(report.record(k,s,True))
   if k!='reference__molecule_entry':pairs.append((k,'reference__molecule_entry',True))
  if not integrated:main.append(report.record(k,s,False))
  if k not in nominees:continue
  for label in ['positive','chemical','full','permuted','reference__molecule_entry']:
   if label!=k:pairs.append((k,label,False))
  for count in (10,48,128,256):
   for rec in report.strata(k,nominees[k][:,:count]):groups.append(dict(depth=count,**rec))
  with np.load(paths(k))as f:
   val=f['forecast'][z.q,idx]
  common[k]=(val[a]>val[w]).astype('f')+.5*(val[a]==val[w])
  ranks.append(dict(method=k,measured_preference=common[k].mean(),pairs=len(a),
        groups=len(np.unique(z.group[z.q[a]])),ties=int((val[a]==val[w]).sum()),
        omitted_both=int(((s.ranks[a]==11)&(s.ranks[w]==11)).sum())))
 for x,y in primary:
  pairs.append((x,y,False))
  for seed in SEEDS:pairs.append((x+'__'+str(seed),y+'__'+str(seed),False))
  for j in ['last','move','search','focus']:
   pairs.append(('integrated__'+x+'__'+j,'integrated__'+y+'__'+j,True))
 with ProcessPoolExecutor(max_workers=min(12,THREADS),mp_context=mp.get_context('fork'))as pool:
  contrasts=list(pool.map(paired,dict.fromkeys(pairs)))
 paired_preference=[dict(method=x,base=y,**grade.interval(z.group[z.q[a]],common[x]-common[y]))
                    for x,y in primary]
 table(ROOT/'summary.tsv',main);table(ROOT/'effects.tsv',contrasts);table(ROOT/'subgroups.tsv',groups)
 table(ROOT/'untied.tsv',ranks);table(ROOT/'preference.tsv',paired_preference)
 io.note(ROOT/'protocol.json',dict(issuer=io.sha(SHELF/'issuance.json'),review=io.sha(Path(__file__)),
    reference=GUARDED,authority=PARENT,development=ENDPOINT,terms=stamp(),calibrated=False,
    arms=list(PLAN),combinations=MIX,primary='full vs chemical, eligible only',correspondence='full vs permuted',
    queries=z.n,measured=len(z.y),alerts=z.veto.sum(),reserved_used=False))
 io.say('SIGNED',io.note(ROOT/'signed.json',{p.name:io.sha(p)for p in ROOT.iterdir()if p.name!='signed.json'}))
if __name__=='__main__':
 torch.set_num_threads(1)
 with threadpool_limits(1):assess()
