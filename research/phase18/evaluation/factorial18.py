"""Independent analysis of chemistry x Pfam calibration feature blocks.

The archived all/none files are read through the same checks as the six
intermediate cells. No fitting or serving module is imported.
"""
from crossed_results18 import *
from itertools import combinations
from scipy.stats import rankdata
import math

PRIMARY=('a','b','c')
MIDDLE=('a','b','c','ab','ac','bc')
GRID=('none',*MIDDLE,'abc')
ANCHOR={'abc':'family','none':'family_dynamic'}
FEATURES={'a':('domain','molecular_function'),'b':('observations','prior_coverage','exposure','early_exposure'),
          'c':('prior','prior_slot','prior_rank')}
ENGINE='402cc2c3315cf709b1f8601f6b0c8abfe801e876ea5dfb627b5efca963edc9a8'
SWITCH='9497aa03c77919c2ef1840e65ebb85b0cbae8a55d96b2835a60d0c32605abaa8'
FIT='d449f7da759abdf94c17b9ed4cdeafc2ee557f15f4da8ee19f21e29558a95596'
REMOTE=BASE/'remote/publication'
DEST=CROSS/'factorial'
B=2400

def authenticated():
 check=jsonread(CROSS/'full/checks.json')
 assert check['guard']==GATE_SHA and check['axis']==FULL and check['full']and check['features_rechecked']
 assert check['code']==sha(H/'crossed_results18.py')and check['estimators']==ENGINE
 assert check['outputs']['receipts']==sha(CROSS/'full/receipts.tsv')
 assert check['outputs']['contrasts']==sha(CROSS/'full/contrasts.tsv')
 assert sha(H/'crossed_static18.py')==FIT
 pre=jsonread(CROSS/'preflight.json')
 assert pre['code']==sha(H/'crossed_inputs18.py')and pre['guard']==GATE_SHA
 assert all(probe['preflight']==sha(CROSS/'preflight.json')for probe in check['source'])
 return table(CROSS/'full/receipts.tsv'),check

def paths(root,name,cell,cf):
 category='colder'if cell in ANCHOR else'static'
 mode=ANCHOR.get(cell,cell)
 return (root/f'journal/{category}_{name}_{mode}_{cf}.json',root/f'results/{category}/{name}/{mode}/pred{cf}.npz')

def columns(names,cell):
 assert set().union(*FEATURES.values())==EXCLUDED
 keep=set().union(*(v for k,v in FEATURES.items()if k in cell))
 return [str(k)for k in names if k not in EXCLUDED or k in keep]

def stable_features(name,z):
 x=load(PACK/(name+'.npz'),'x')['x']
 t=z['ids'].ravel();index=t.argsort(kind='stable')
 same_target=t[index][:-1]==t[index][1:];rows=[]
 for key,features in FEATURES.items():
  for col in features:
   v=x[:,:,list(z['columns']).index(col)].ravel();order=v[index]
   varies=np.unique(t[index][1:][same_target&(order[1:]!=order[:-1])])
   if key=='c':assert len(varies)>100
   else:assert len(varies)==0
   if col=='observations':assert np.all(v==0)
   rows.append(dict(panel=name,block=key,column=col,nominees=len(v),protein_count=len(np.unique(t)),
              proteins_varying=len(varies),unique=len(np.unique(v)),minimum=float(v.min()),maximum=float(v.max())))
 return rows

def guard_table(z,info):
 values={}
 for cf in range(5):
  for tf in range(4):
   card,_,_,_,_=inspect_mask(z,info,'family',cf,tf)
   values[cf,tf]=card
 return values

def read_one(root,name,z,info,cards,earlier,config,cell,cf):
 journal,path=paths(root,name,cell,cf);record=jsonread(journal)
 mode=ANCHOR.get(cell,cell)
 assert record['source']==info['sha256']
 assert len(record['folds'])==4 and record['cross']==hashlib.sha256(json.dumps(record['folds'],sort_keys=True).encode()).hexdigest()
 files={k.replace('\\','/'):v for k,v in record['files'].items()}
 assert len(files)==17 and files['publication/'+path.relative_to(root).as_posix()]==sha(path)
 assert str(record['job'])!='local'
 ends={}
 if cell in ANCHOR:
  match=earlier[(earlier.panel==name)&(earlier['mode']==mode)&(earlier.query_fold==cf)]
  assert len(match)==1 and match.iloc[0].journal==sha(journal)and match.iloc[0].output==sha(path)
 else:
  ends={k:sha(paths(root,name,k,cf)[0])for k in ANCHOR}
  assert record['code']==FIT and record['engine']==ENGINE and record['decisions']==SWITCH
  assert record['endpoints']==ends
  expected_slot=MIDDLE.index(cell)*10+(5 if name=='family1'else 0)+cf+1
  assert record['slot']==expected_slot
 for tf,entry in enumerate(record['folds']):
  signature=dict(cards[cf,tf],mode=mode,code=ENGINE,columns=columns(z['columns'],cell))
  if cell not in ANCHOR:
   signature.update(code=FIT,engine=ENGINE,decisions=SWITCH,endpoints=ends,seed=90711+17+71*cf)
  assert entry==signature,(name,mode,cf,tf)
  cat='colder'if cell in ANCHOR else'static'
  for member in ('basis.json','reported.txt','recovered.txt','conditional.txt'):
   assert len(files[f'publication/models/{cat}/{name}/{mode}/{cf}/{tf}/{member}'])==64
 ix=np.flatnonzero(z['fold']==cf);base=z['original'][ix];ids=z['ids'][ix]
 d=load(path,'index','valid','scores','synchronous',*RULES)
 same(d['index'],ix);assert d['scores'].shape==(len(ix),12,3)
 for k in RULES:
  verify_slots(d[k],base,ids,z['supported'])
  same(d[k],recalc(ids,base,z['supported'],d['scores'],config[k]))
 sync=np.zeros((len(z['fold']),4),bool);sync[z['q'],z['family'][z['t']]]=True
 whole=sync[ix].sum(1)==1;same(whole,d['valid'])
 coherent=d['synchronous'];same(coherent[~whole],base[~whole])
 verify_slots(coherent,base,ids,z['supported'])
 # Only the nominees in the unique assay block have the same model in both
 # diagnostics. Their relative order follows from the committed candidate scores.
 block=sync[ix].argmax(1)
 eligible=(z['family'][ids]==block[:,None])&whole[:,None]
 p,h=probabilities(d['scores'],config['joint_evidence']);c=config['joint_evidence']
 u=c['unknown_scale']*np.log(p+.00004)-c['weak_t']*h/(p+h+.003)-c['decay_t']*np.log(np.arange(1.,13.))
 order=np.take_along_axis(ids,np.argsort(-np.where(eligible,u,-np.inf),axis=1,kind='stable'),axis=1)
 is_this=whole[:,None]&(~z['supported'][coherent])&(z['family'][coherent]==block[:,None])
 a,b=np.nonzero(is_this);same(coherent[a,b],order[a,is_this.cumsum(1)[a,b]-1])
 return d,dict(panel=name,cell=cell,fold=cf,job=record['job'],release=record['release'],slot=record['slot'],
    file=sha(path),journal=sha(journal),cross=record['cross'],seconds=record['seconds'])

def read_all(name,z,s,info,earlier,cells):
 cfg=jsonread(PUB/f'journal/switchpilot_{name}.json')['spec']['config']
 masks0=guard_table(z,info);ranks={};sync={};receipts=[];measured={}
 valid=np.zeros(s.n,bool)
 row,slot=np.where(z['train_label']>=0)
 assert len(row)==info['measured_in_prefix']
 q=z['q'].astype('i8')*AXIS+z['t'];pairs=row*AXIS+z['ids'][row,slot]
 credited=np.flatnonzero(s.scopes['held_only'])[np.searchsorted(q,pairs)]
 same(s.y[credited],z['train_label'][row,slot]);same(s.q[credited],row);same(s.t[credited],z['ids'][row,slot])
 for cell in cells:
  primary=np.empty_like(z['original']);conditional=primary.copy()
  scores=np.empty((s.n,12,3),dtype='f4')
  for cf in range(5):
   d,meta=read_one(REMOTE,name,z,info,masks0,earlier,cfg,cell,cf)
   receipts.append(meta);ix=d['index']
   primary[ix]=d['joint_evidence'];conditional[ix]=d['synchronous'];valid[ix]=d['valid'];scores[ix]=d['scores']
  ranks[cell]=sc._pair_rank(primary,s.q,s.t);sync[cell]=sc._pair_rank(conditional,s.q,s.t)
  measured[cell]=scores[row,slot]
  stamp(name,cell,'five receipts checked')
 return ranks,sync,valid,receipts,credited,measured

def weights():
 """Contrasts are coefficients on the eight matched cell means."""
 one={k:np.eye(8)[i]for i,k in enumerate(GRID)}
 def key(selected):return ''.join(sorted(selected))or'none'
 def bits(cell):return set(cell)if cell!='none'else set()
 w={'all_vs_none':one['abc']-one['none']}
 for label in PRIMARY:
  w['only_'+label]=one[label]-one['none']
  w['last_'+label]=one['abc']-one[key(set('abc')-{label})]
  w['shapley_'+label]=np.zeros(8)
  for subset in GRID:
   chosen=bits(subset)
   if label in chosen:continue
   multiplicity=(1/6 if len(chosen)==1 else 1/3)
   w['shapley_'+label]+=multiplicity*(one[key(chosen|{label})]-one[subset])
 for k in (1,2,3):
  for labels in combinations('abc',k):
   w[('main_'if k==1 else'interaction_')+''.join(labels)]=np.asarray([
     (-1.)**len(set(labels)-bits(cell))/2**(3-k)for cell in GRID])
 assert np.allclose(sum(w['shapley_'+k]for k in PRIMARY),w['all_vs_none'])
 assert np.allclose(np.stack(list(w.values())).sum(1),0)
 return w

def group_matrix(s,mask,ranks):
 """A positive-bearing chemical query contributes exactly once here."""
 q=s.q[mask];t=s.t[mask];y=s.y[mask]
 metrics={k:sc._query_metrics(s.n,q,y,r[mask])for k,r in ranks.items()}
 pos=metrics[GRID[0]]['active']>0
 def series(field):
  return np.column_stack([metrics[k][field][pos]for k in GRID])
 ap=series('map10_all')
 tx=np.column_stack([credit(s.n,q,t,y,ranks[k][mask])for k in GRID])
 same(metrics['abc']['active'],metrics['none']['active'])
 assert np.allclose(ap.mean(0),tx.sum(0),rtol=0,atol=1e-12)
 delta=np.column_stack([[(r[mask][y==1]>0).sum()for r in [ranks[k]for k in GRID]],
                        [(r[mask][y==0]>0).sum()for r in [ranks[k]for k in GRID]]])
 return dict(pos=pos,ap=ap,target=tx,counts=delta,hit=series('hit1'),recall=series('recall10'),A=count(y==1),W=count(y==0))


def weighted_by_study(s,mask,ranks):
 """Equal weights for each positive study, then each positive query in that study."""
 k=mask[s.report_pair]
 pairs=np.unique(np.column_stack((s.study[k],s.report_pair[k])),axis=0)
 ix=pairs[:,1]
 units,g=np.unique(np.column_stack((pairs[:,0],s.q[ix])),axis=0,return_inverse=True)
 g=g.ravel();n=len(units)
 sheet=np.column_stack([sc._query_metrics(n,g,s.y[ix],ranks[key][ix])['map10_all']for key in GRID])
 good=np.isfinite(sheet[:,0]);assert np.all(np.isfinite(sheet)==good[:,None])
 labels=units[good,0];docs,group,size=np.unique(labels,return_inverse=True,return_counts=True)
 group=group.ravel()
 sample=np.zeros((len(docs),8),'f8');np.add.at(sample,group,sheet[good]);sample/=size[:,None]
 queries=units[good,1]
 components=np.unique(np.column_stack((labels,s.component[queries])),axis=0)
 same(components[:,0],docs)
 return dict(doc=docs,group=group,queries=queries,scores=sample,clusters=components[:,1])

def omit(s,mask,ranks,bank,data,coef):
 pos=bank['pos'];q=s.q[mask];t=s.t[mask];y=s.y[mask]
 effect=bank['target']@coef;candidate=int(np.argmax(abs(effect)))
 take=t!=candidate
 ap=np.column_stack([sc._query_metrics(s.n,q[take],y[take],ranks[k][mask][take])['map10_all']for k in GRID])
 eligible=np.isfinite(ap[:,0])
 assert np.all(np.isfinite(ap)==eligible[:,None])
 net=ap[eligible]@coef
 lo,hi=sc._cluster_boot(net[:,None],s.component[eligible],B,7263)[:,0]
 aggregate=np.zeros(s.n)
 aggregate[pos]=bank['ap']@coef
 probe=data['queries'];hits=np.bincount(probe,minlength=s.n)
 vec=np.bincount(data['group'],weights=aggregate[probe]/hits[probe],minlength=len(data['doc']))
 assert np.isclose(vec.sum(),aggregate.sum(),atol=1e-10)
 index=abs(vec).argmax();document=data['doc'][index]
 keep=pos.copy();keep[s.q[s.report_pair[s.study==document]]]=False
 choice=aggregate[keep]
 a,b=sc._cluster_boot(choice[:,None],s.component[keep],B,7263)[:,0]
 return dict(largest_target=str(assets()[1]['acc'][candidate]),target_credit=effect[candidate],
    omit_target=net.mean(),omit_target_lo=lo,omit_target_hi=hi,largest_study=int(document),study_credit=vec[index]/count(pos),
    omit_study=choice.mean(),omit_study_lo=a,omit_study_hi=b)

def analyse(s,scope,mask,ranks,truth):
 bank=group_matrix(s,mask,ranks)
 common=dict(panel=s.name,scope=scope,positive=count(bank['pos']),A=bank['A'],W=bank['W'])
 effects=weights()
 if scope not in ('held','synchronous'):
  effects={k:v for k,v in effects.items()if k.startswith(('main_','last_','all_'))}
 matrix=np.column_stack(list(effects.values()))
 changes=bank['ap']@matrix
 clusters=s.component[bank['pos']]
 lo,hi=sc._cluster_boot(changes,clusters,B,7263)
 studied=weighted_by_study(s,mask,ranks)
 spread=studied['scores']@matrix
 p,q=sc._cluster_boot(spread,studied['clusters'],B,7263)
 cells=[];rows=[]
 for k,key in enumerate(GRID):
  row=dict(**common,cell=key,MAP=bank['ap'][:,k].mean(),paper_MAP=studied['scores'][:,k].mean(),
      A10=int(bank['counts'][k,0]),W10=int(bank['counts'][k,1]),hit1=bank['hit'][:,k].mean(),recall=bank['recall'][:,k].mean())
  if key in ANCHOR and scope in ('held','mixed','coactive','both_banks','synchronous'):
   ref=ANCHOR[key]+('_same'if scope=='synchronous'else'')
   match=truth[(truth.panel==s.name)&(truth.scope==scope)&(truth.method==ref)&(truth.comparator==PRE)]
   assert len(match)==1
   for col in ('MAP','A10','W10','hit1','recall'):
    assert np.isclose(row[col],match.iloc[0][col],atol=1e-12,rtol=0),(s.name,scope,key,col)
  cells.append(row)
 for i,(label,w)in enumerate(effects.items()):
  da,dw=w@bank['counts']
  row=dict(**common,effect=label,delta=float(changes[:,i].mean()),lo=lo[i],hi=hi[i],dA=da,dW=dw,
    dHit1=bank['hit'].mean(0)@w,dRecall=bank['recall'].mean(0)@w,papers=len(spread),
    macro=spread[:,i].mean(),macro_lo=p[i],macro_hi=q[i])
  if scope=='held'and label.startswith(('main_','all_','last_')):row.update(omit(s,mask,ranks,bank,studied,w))
  rows.append(row)
 assert np.isclose(sum(r['delta']for r in rows if r['effect'].startswith('shapley_')),rows[0]['delta'],atol=1e-12)if scope in ('held','synchronous')else True
 if scope=='held':
  main=changes[:,[i for i,k in enumerate(effects)if k.startswith('main_')]]
  assert main.shape[1]==3
  return cells,rows,(main,clusters)
 return cells,rows,None

def discriminability(s,ix,scores):
 """Within-publication, within-protein measured sign discrimination."""
 assert len(np.unique(ix))==len(ix)
 eligible=np.isin(s.report_pair,ix)
 reports=np.unique(np.column_stack((s.study[eligible],s.report_pair[eligible])),axis=0)
 pairs=reports[:,1];lookup=np.full(len(s.t),-1,'i4');lookup[ix]=np.arange(len(ix))
 where=lookup[pairs];assert np.all(where>=0)
 sets=np.column_stack((reports[:,0],s.t[pairs]))
 options={'conditional':1,'recovered':2,'reporting':0}
 blocks,g=np.unique(sets,return_inverse=True,axis=0);g=g.ravel()
 y=s.y[pairs];condition=y==1
 arrange=g.argsort(kind='stable')
 boundaries=np.r_[0,np.cumsum(np.bincount(g))]
 stacked=np.stack([scores[k][where]for k in GRID],axis=-1).astype('f8')
 auc=[];meta=[]
 for k,(start,end)in enumerate(zip(boundaries[:-1],boundaries[1:])):
  rows=arrange[start:end];a=condition[rows]
  n=count(a);m=len(rows)-n
  if not n*m:continue
  related=np.unique(s.component[s.q[pairs[rows]]])
  assert len(related)==1
  values=rankdata(stacked[rows],method='average',axis=0)
  auc.append((values[a].sum(axis=0)-n*(n+1)/2)/(n*m))
  meta.append((int(blocks[k,0]),int(blocks[k,1]),int(related[0]),n,m))
 assert len(auc)>1
 auc=np.stack(auc);doc,target,cluster,active,weak=np.asarray(meta).T
 common=dict(panel=s.name,studies=len(set(doc)),proteins=len(set(target)),units=len(doc),active_occurrences=int(active.sum()),
    weak_occurrences=int(weak.sum()),comparisons=int(active@weak),components=len(set(cluster)))
 effects=weights()
 coeff=np.column_stack(list(effects.values()));output=[]
 for head,j in options.items():
  data=auc[:,j]
  values=data@coeff
  lo,hi=sc._cluster_boot(values,cluster,B,7263)
  macro=data.mean(0)
  grouped=np.column_stack([np.bincount(target,weights=v,minlength=AXIS)for v in data.T])
  protein=np.unique(target);m=(grouped[protein]/np.bincount(target,minlength=AXIS)[protein,None]).mean(0)
  for i,label in enumerate(effects):
   row=dict(**common,head=head,effect=label,delta=values[:,i].mean(),lo=lo[i],hi=hi[i],
     per_protein_change=m@coeff[:,i],**{'auc_'+key:macro[k]for k,key in enumerate(GRID)})
   output.append(row)
 return output

def simultaneous(paired):
 """Studentized max absolute deviation over 3 main effects and 2 panels.

    A common resampling weight follows the connected chemistry and study
    component across both panels. The interval is conditional on these fits.
 """
 union=np.unique(np.concatenate([a[1]for a in paired.values()]))
 n=len(union);sums=np.zeros((n,6));denoms=np.zeros_like(sums)
 tags=[]
 for j,(name,(changes,groups))in enumerate(paired.items()):
  ix=np.searchsorted(union,groups)
  sl=slice(3*j,3*j+3)
  np.add.at(sums[:,sl],ix,changes)
  denoms[:,sl]=np.bincount(ix,minlength=n)[:,None]
  tags.extend([(name,'main_'+k)for k in PRIMARY])
 observed=sums.sum(0)/denoms.sum(0)
 rng=np.random.default_rng(937183);estimates=np.empty((B,6))
 step=max(1,min(180,1000000//n))
 for start in range(0,B,step):
  r=min(B-start,step)
  draws=rng.integers(n,size=(r,n),dtype='i4')
  freq=np.bincount((n*np.arange(r)[:,None]+draws).ravel(),minlength=n*r).reshape(r,n)
  estimates[start:start+r]=(freq@sums)/(freq@denoms)
 sd=estimates.std(0,ddof=1)
 assert np.all(np.isfinite(estimates))and np.all(sd>0)
 critical=np.quantile(np.max(abs(estimates-observed)/sd,axis=1),.95)
 return [dict(panel=name,effect=effect,delta=observed[j],lo=observed[j]-critical*sd[j],hi=observed[j]+critical*sd[j],
   critical=critical,se=sd[j],components=n)for j,(name,effect)in enumerate(tags)]


def display(name,cell,indices):
 return [dict(panel=name,cell=cell,query_fold=i)for i in indices]
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--probe',action='store_true',help='Verify completed cells only. No final tables are written.')
 args=parser.parse_args()
 old,card=authenticated()
 truth=table(CROSS/'full/contrasts.tsv')
 evidence={k:[]for k in ('receipts','columns','cells','effects','measured')};paired={}
 for name in HELD:
  s,z,info=panel(name,compare_features=False)
  cohort=next(v for v in card['source']if v['name']==name)
  assert info['sha256']==cohort['inputs'] and cohort['source']==s.source
  evidence['columns']+=stable_features(name,z)
  complete=[c for c in GRID if all(all(p.exists()for p in paths(REMOTE,name,c,k))for k in range(5))]
  if args.probe:
   ranks,sync,valid,records,ix,scores=read_all(name,z,s,info,old,complete)
   for cell in complete:
    mask=s.scopes['held_only'];row=descriptive(ranks[cell][mask],s.q[mask],s.t[mask],s.y[mask],s.n)
    stamp(name,cell,'verified MAP %.6f A %d W %d'%(row['MAP'],row['hits'].sum(),row['weak'].sum()))
   continue
  assert tuple(complete)==GRID,(name,complete)
  ranks,sync,valid,records,ix,scores=read_all(name,z,s,info,old,GRID)
  evidence['receipts']+=records
  evidence['measured']+=discriminability(s,ix,scores)
  held=s.scopes['held_only']
  known=masks(s)
  scopes={'held':held,'mixed':s.scopes['all'],'both_banks':known['both_banks_unseen'],
          'coactive':dual_active(s),'synchronous':held&valid[s.q]}
  for key,mask in scopes.items():
   cells,rows,results=analyse(s,key,mask,sync if key=='synchronous'else ranks,truth)
   evidence['cells']+=cells;evidence['effects']+=rows
   if key=='held':paired[name]=results
   stamp(name,key,'verified',len(rows),'contrasts')
  del s,z,ranks,sync;gc.collect()
 if args.probe:return
 evidence['simultaneous']=simultaneous(paired)
 for value in evidence['simultaneous']:
  simple=next(r for r in evidence['effects']if r['scope']=='held'and r['panel']==value['panel']and r['effect']==value['effect'])
  assert abs(simple['delta']-value['delta'])<1e-12
 assert len(evidence['receipts'])==80
 signatures={}
 for key,rows in evidence.items():
  path=H/f'factorial_{key}.tsv'
  sc._save(path,rows)
  signatures[key]=sha(path)
 note=dict(code=sha(Path(__file__)),worker=FIT,scorer=sha(H/'crossed_results18.py'),
   parent=sha(CROSS/'full/checks.json'),guard=GATE_SHA,axis=FULL,complete=True,inputs=card['source'],
   blocks=FEATURES,bootstrap=B,rows={k:len(v)for k,v in evidence.items()},outputs=signatures)
 logjson(H/'factorial_sources.json',note)
 stamp('Validated all 80 endpoint and intermediate tasks',note['rows'])
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions are required')
 main()
