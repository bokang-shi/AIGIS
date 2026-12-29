"""Post-lock paired scoring for the screened development libraries.

Unknown-only nominations are separate from returned 20,429-protein lists.
Known identities and their positions are invariant within each anchor.
"""
from series_dense_io18 import *
import series_paced_apply18 as predict
import joint_panel_audit18 as assess
from series_dispatch18 import BASES,LAUNCH,FRONT
from collections import defaultdict
from types import SimpleNamespace
ORDER=('mixed','forward','disjoint','mixed_reassign','forward_reassign','mixed_matched')
def forecast_folder(mode):return predict.archive()/'release'/mode
def resolve(mode):
 d=forecast_folder(mode)
 card=load(d/'receipt.json')
 config=card['contract']
 assert config['source']==LOCK and config['axis']==AXIS
 assert config['method']==predict.frame()and config['mode']==mode
 assert config['fit']==sha(predict.archive()/'fit/final/receipt.json')
 assert set(card['nominees'])==set(LAUNCH)
 for k in ('offers','decisions'):pin(d/(k+'.npz'),card[k])
 return card
def read_prediction(mode,card):
 d=forecast_folder(mode)
 selected=read(d/'decisions.npz')
 rows=selected.pop('index');eligible=selected.pop('eligible')
 assert set(selected)==set(card['ranks'])and len(rows)==card['graph']['rows']
 other=read(d/'offers.npz','index','known',*LAUNCH)
 np.testing.assert_array_equal(rows,other.pop('index'))
 known=other.pop('known');assert known.sum()==1593 and known.dtype==bool
 assert stamp(known)==card['known']and stamp(rows)==card['graph']['subjects']
 assert stamp(rows)==predict.blend_source(mode)[1]['source']['roster']
 assert len(eligible)==len(rows)and int(eligible.sum())==card['graph']['eligible']
 parent={k:v['base']for k,v in card['changed'].items()}
 assert set(selected)==set(parent)|set(BASES)
 fixed=predict.anchor_data(mode,rows)
 for k,y in selected.items():
  assert y.shape==(len(rows),10)and stamp(y)==card['ranks'][k]
  assert y.min()>=0 and y.max()<20429 and (np.diff(np.sort(y,axis=1),axis=1)>0).all()
  if k in BASES:
   np.testing.assert_array_equal(y,fixed[k]);continue
  leader=selected[parent[k]]
  direct=known[leader]
  np.testing.assert_array_equal(known[y],direct)
  np.testing.assert_array_equal(y[direct],leader[direct])
  np.testing.assert_array_equal(y[~eligible],leader[~eligible])
  assert int(np.any(y!=leader,1).sum())==card['changed'][k]['edited']
 for k,y in other.items():
  assert y.shape==(len(rows),24)and stamp(y)==card['nominees'][k]
  assert y.min()>=0 and y.max()<20429 and not known[y].any()and (np.diff(np.sort(y,axis=1),axis=1)>0).all()
 return SimpleNamespace(rows=rows,known=known,eligible=eligible,orders=selected,offers=other,parent=parent)
def examples(mode):
 return ('new_scaffold','strict_excluded')if mode.startswith('forward')else('identity','no_leader','hard','hard_no_leader')
def eligible(mode):return ('new_scaffold',)if mode.startswith('forward')else('identity','rare')
def tests(parent):
 out=list(parent.items())+[('agreement','correct'),('broad_spare','broad')]
 for k,h in parent.items():
  t=k.rsplit('_',1)
  if t[1]in FRONT:out.append((k,t[0]+'_single'))
 for k in LAUNCH:
  if k!='single':out.append(('offer_'+k,'offer_single'))
 for k in ('single','centred','collective','specialist','mixture'):out.append(('offer_'+k,'offer_event'))
 return out
def omissions(d,z,b):
 value=z.ap-b.ap
 influence=z.protein-b.protein
 def biggest(u):return int(np.abs(u).argmax())
 def omit(rows):
  if len(rows)==0:return float(value.mean())
  take=~np.isin(d.valid,rows)
  return float(value[take].mean())if take.any()else''
 winner=biggest(influence)
 group,g=np.unique(d.group,return_inverse=True)
 g=g.ravel();effects=np.bincount(g,weights=value)
 component=g!=biggest(effects)
 report=d.report;report_count=len(report['valid'])
 # Every publication-query is a unit for the paper influence check.
 # Conservatively remove whole molecules appearing in that publication.
 rev=np.full(report_count,-1,'i4')
 rev[report['valid']]=report['group']
 target=biggest(z.study-b.study)
 affected=d.q[report['pair'][rev[report['row']]==target]]
 return dict(influence=str(d.acc[winner])if np.abs(influence).max()>0 else'none',
    drop_receptor=omit(d.q[d.t==winner]),drop_paper=omit(affected),
    drop_component=float(value[component].mean())if component.any()else'',
    leader_share=float(np.max(np.abs(influence))/np.abs(influence).sum())if np.abs(influence).sum()else 0.)
def paired(d,src,contrasts,common):
 e=[src[k].ap-src[h].ap for k,h in contrasts]
 lo,hi,n=assess.intervals(d.group,e)
 for j,(k,h)in enumerate(contrasts):
  z=src[k];b=src[h]
  diff={m:z.measures[m]-b.measures[m]for m in ('A','W','A1','W1','targets','study','macro','recall')}
  yield dict(**common,method=k,control=h,competition='unfamiliar'if k.startswith('offer_')else'full',
    map10=z.measures['map10'],prior=b.measures['map10'],delta=float(e[j].mean()),lo=lo[j],hi=hi[j],
    groups=n,win=int((e[j]>0).sum()),loss=int((e[j]<0).sum()),**{'d'+m:v for m,v in diff.items()},
    gain_A=int((z.A&~b.A).sum()),gain_W=int((z.W&~b.W).sum()),loss_A=int((b.A&~z.A).sum()),loss_W=int((b.W&~z.W).sum()),
    **omissions(d,z,b))
def breadth(d,src,context):
 for k,v in src.items():
  if k not in BASES and k.rsplit('_',1)[-1]not in ('single','event','specialist','collective','mixture'):continue
  hit=np.bincount(d.t[v.A],minlength=20429)
  weak=np.bincount(d.t[v.W],minlength=20429)
  seen=np.bincount(d.t[d.y==0],minlength=20429)
  for t,total in zip(d.active_targets,d.totals,strict=True):
   yield dict(mode=context['mode'],scope=d.scope,method=k,protein=str(d.acc[t]),active=int(total),weak=int(seen[t]),
            A=int(hit[t]),W=int(weak[t]),map_credit=float(v.protein[t])/len(v.ap))
def measure(d,f,mode,results):
 prior=dict(mode=mode,panel=d.name,scope=d.scope,**d.rows,papers=d.papers)
 assert f.known[d.t].all()if d.name=='supported_late'else not f.known[d.t].any()
 src={}
 if d.name=='supported_late':
  for k in BASES:
   h=assess.accuracy(d,f.orders[k])
   src[k]=h
   results['invariance'].append(dict(**prior,anchor=k,tests=sum(v==k for v in f.parent.values()),**h.measures))
  return {}
 for k,v in f.orders.items():src[k]=assess.accuracy(d,v)
 for k,v in f.offers.items():src['offer_'+k]=assess.accuracy(d,v[:,:10])
 for k,v in src.items():
  challenge='unfamiliar'if k.startswith('offer_')else'full'
  results['metrics'].append(dict(**prior,method=k,competition=challenge,**v.measures))
 for k,v in f.offers.items():
  take=(v[d.ix]==d.t[:,None]).any(1)
  a=take&(d.y==1);w=take&(d.y==0)
  results['nominations'].append(dict(**prior,method=k,A24=int(a.sum()),W24=int(w.sum()),targets24=len(np.unique(d.t[a])),
       matched_A=int((a&f.eligible[d.ix]).sum())))
 results['effects'].extend(paired(d,src,tests(f.parent),prior))
 if d.scope in ('identity','new_scaffold'):results['targets'].extend(breadth(d,src,prior))
 return src
def controls(d,mode,src,prior,rows):
 headers=dict(test=mode,method_source=predict.base(mode),scope=d.scope,positive=len(d.valid))
 chosen=[k for k in src if k not in BASES and k.rsplit('_',1)[-1]in ('single','series','specialist','collective','mixture')]
 for k in (*BASES,'offer_single','offer_event'):
  assert np.array_equal(prior[k].rank,src[k].rank),k
 combined=prior|{'control_'+k:v for k,v in src.items()}
 for q in paired(d,combined,[(k,'control_'+k)for k in chosen],headers):
  rows.append(q)
def evaluate(records,meta,arrays,known):
 result=defaultdict(list);holders={}
 for mode in ORDER:
  f=records(mode)
  np.testing.assert_array_equal(f.known,known)
  root=predict.base(mode)
  for name,scopes in [('supported_late',eligible(mode)),('offaxis',examples(mode))]:
   for scope in scopes:
    d=assess.pack_panel(name,scope,meta,arrays,f.rows)
    src=measure(d,f,mode,result)
    if not src:continue
    if mode==root:holders[root,scope]=src
    else:controls(d,mode,src,holders[root,scope],result['controls'])
  del f
  print('scored',mode,len(result['effects']),flush=True)
 return result
def main():
 t0=time.monotonic()
 headers={m:resolve(m)for m in ORDER}
 sealed={m:sha(forecast_folder(m)/'receipt.json')for m in ORDER}
 for v in headers.values():assert v['shards']==headers['mixed']['shards']
 for k,h in headers['mixed']['shards'].items():pin(predict.archive()/'dense'/(k+'.json'),h)
 target=predict.archive()/'assessment';target.mkdir(parents=True,exist_ok=True)
 receipt=target/'report.json'
 source=dict(program={k:sha(HERE/k)for k in ('series_paced_post18.py','series_paced_apply18.py','joint_panel_audit18.py')},
     scores=sealed,parameters=headers['mixed']['contract']['fit'],packet=assess.PACKET)
 if receipt.exists():
  doc=load(receipt);assert doc['source']==source
  for k,h in doc['tables'].items():pin(target/(k+'.tsv'),h)
  print('verified',sha(receipt));return
 meta,queries=assess.labels(False)
 prior=assess.ledger(False)[1]/'independent.npz'
 known=read(pin(prior,meta['files']['independent']),'known')['known']
 tables=evaluate(lambda mode:read_prediction(mode,headers[mode]),meta,queries,known)
 files={k:assess.export(target/(k+'.tsv'),rows)for k,rows in tables.items()}
 text(receipt,dict(source=source,tables=files,job=os.environ['PBS_JOBID'],
      seconds=time.monotonic()-t0,sizes={k:len(rows)for k,rows in tables.items()}))
 print('verified',sha(receipt))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Require assertions')
 main()
