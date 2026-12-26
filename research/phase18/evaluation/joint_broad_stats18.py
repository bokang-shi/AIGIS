"""Report Joint Prediction effects relative to the exact independent anchor.

Chemistry and policies are frozen first. This program is the only stage of
the full library assessment that receives any assay outcome arrays.
"""
from joint_broad_forecast18 import *
from joint_broad_eval18 import cohorts,fast
from joint_broad_identity18 import groups
from score18 import _pair_rank,_query_metrics,_save
from rank_contrasts18 import compare,paired_bounds
from rank_weighted_eval18 import hit_uncertainty,discrimination
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import pandas as pd
DESTINATION=DEST/'report'
CODE=('joint_broad_eval18','joint_broad_stats18','joint_broad_validate18','score18',
      'rank_contrasts18','rank_weighted_eval18','rank_spatial_input18')
CANDIDATES=('sure_dual_agree','early_dual')
TRIALS=(*CANDIDATES,'sure_dual','early_dual_agree','sure_dual_review','early_dual_review',
       'sure_dual_order','early_dual_order','shield_dual_agree','shield_dual','sure_member_only','early_member_only',
       'sure_bridge','early_bridge','sure_scarcity')
def protocol():
 assert freeze()=='9b5c3e13befaf935ff81be90b55b1dd55cb2aa47d20ed0da36162d443c4b1a99'
 contract=sha(TRIAL)
 for k in STRESSES:verify(k,contract)
 proof=load(DEST/'validation.json')
 assert proof['schedule']==contract and proof['raw']['independent']==20000
 return dict(code={k+'.py':sha(H/(k+'.py'))for k in CODE},schedule=contract,
      predictions={k:sha(ROOT_OUT/(k+'.json'))for k in STRESSES},replay=sha(DEST/'validation.json'))
def pick(kind,base=None):
 with np.load(ROOT_OUT/(kind+'.npz'),allow_pickle=False)as z:
  return {k:z[k]for k in z.files if base is None or k in base}
def plain(a):
 return {KEYS[k]:a.fields[k].astype('i2')for k in BASES}
def reference(k):return k.split('_')[0]
def overall(a,panels):
 rows=[];responses=[]
 ids=np.arange(len(a.sources))
 for kind in STRESSES:
  compared={**plain(a),**pick(kind)}
  for name,s in panels.items():
   scope='new_scaffold' if kind.startswith('forward')else 'identity'
   chunks=[scope]
   if kind.startswith('forward'):chunks+=['chronology']
   if name=='offaxis':chunks+=['strict_excluded'] if kind.startswith('forward')else ['no_leader']
   if kind=='mixed':chunks+=['rare']if name=='supported_late'else ['hard','hard_no_leader','unseen_scaffold']
   for tag in dict.fromkeys(chunks):
    table=fast(s,tag,ids,compared)
    base={x['method']:x for x in table}
    for v in table:
     k=v['method'];r=base[reference(k)]
     condition=s.scope[tag]
     v.update(library=kind,reference=reference(k),baseline=r['map10'],delta=v['map10']-r['map10'],
        hit_change=v['A']-r['A'],weak_change=v['W']-r['W'],active_targets=len(np.unique(s.s.t[condition&(s.s.y==1)])),
        queries=len(np.unique(s.s.q[condition])))
     rows.append(v)
  del compared
  print('assessed',kind,flush=True)
 return rows

def linked(a,mode):
 # All reporting, alias, scaffold and retained peer contacts enter
 # the cluster-concentration warning. A shared earlier reference is fixed.
 meta=a.chem['info'][:,2]
 n=len(meta)
 peers,weights=libraries(a,mode)
 u,k=np.nonzero(weights>CHEM);v=peers[u,k]
 assert (v>=0).all()
 n0=meta.max()+1
 graph=coo_matrix((np.ones(len(u),bool),(meta[u],meta[v])),shape=(n0,n0))
 _,label=connected_components(graph,directed=False)
 return label[meta],len(u),int(n0)

def effects(a,panels):
 stats=[];hits=[];auc=[];depend=[]
 baseline=plain(a)
 portfolio=dict(mixed=TRIALS,forward=(*CANDIDATES,'sure_dual','early_dual_agree','sure_dual_order','early_dual_order'),
    disjoint=CANDIDATES,source=CANDIDATES,random_8=CANDIDATES,random_96=CANDIDATES,
    random_960=CANDIDATES,scaffold_96=CANDIDATES,opposite=CANDIDATES)
 for k,candidates in portfolio.items():
  joint=pick(k,candidates)
  conditions,links,initial=linked(a,k)
  live={**baseline,**joint};tests=[(m,reference(m))for m in candidates]
  if k in ('mixed','forward','source'):
   null=pick(k+'_random',CANDIDATES)
   live.update({m+'_random':v for m,v in null.items()})
   tests.extend((m,m+'_random')for m in CANDIDATES)
   tests.extend((m+'_random',reference(m))for m in CANDIDATES)
  if k in ('mixed','forward'):
   tests.extend((m,reference(m)+'_dual_order')for m in CANDIDATES)
   tests.extend((m,reference(m)+'_dual_agree')for m in ('sure_dual','early_dual'))
  if k=='mixed':
   live.update(pick('mixed',('sure_self','early_self')))
   tests.extend((m,reference(m)+'_self')for m in CANDIDATES)
   tests.extend((m,reference(m))for m in ('early_self','sure_self'))
   scope=pick('source',CANDIDATES)
   live.update({m+'_source':v for m,v in scope.items()})
   tests.extend((m,m+'_source')for m in CANDIDATES)
  for name,r in panels.items():
   s=r.s;subset=r.index
   scopes=['new_scaffold','chronology']if k=='forward'else ['identity']
   if name=='offaxis'and k in ('mixed','disjoint','source','forward'):
    scopes+=['strict_excluded']if k=='forward'else ['no_leader']
   if k=='mixed':scopes+=['rare']if name=='supported_late'else ['hard','hard_no_leader']
   expanded={}
   for m,v in live.items():
    # Expand for pair lookup only. All evaluations mask unsupported rows.
    mat=np.broadcast_to(np.arange(10,dtype='i4'),(s.n,10)).copy()
    mat[r.mapping[subset]]=v[subset]
    expanded[m]=mat
   for tag in scopes:
    mask=r.scope[tag]
    assert (r.reverse[s.q[mask]]>=0).all()
    q=np.unique(s.q[mask&(s.y==1)])
    _,c=np.unique(conditions[r.reverse[q]],return_counts=True)
    depend.append(dict(panel=name,scope=tag,library=k,reference_groups=initial,all_retained_links=links,
       positive=len(q),groups=len(c),largest=int(c.max()),dominant_fraction=float(c.max()/c.sum()),
       effective_groups=float(c.sum()**2/(c.astype('d')**2).sum())))
    if not (mask&(s.y==0)).any():continue
    delta=compare(s,tag,mask,expanded,tests)
    stats.extend(dict(library=k,**row)for row in delta)
    shift=hit_uncertainty(s,tag,mask,expanded,tests)
    hits.extend(dict(library=k,**row)for row in shift)
    if k in ('mixed','forward','disjoint'):
     sign=discrimination(s,tag,mask,expanded,tests)[0]
     auc.extend(dict(library=k,**row)for row in sign)
   del expanded
  print('paired',k,flush=True)
 return dict(contrasts=stats,hits=hits,discrimination=auc,dependency=depend)

def by_count(a,panels):
 out=[];identity=np.arange(len(a.sources))
 for mode in ('mixed','forward','disjoint','source','random_96','scaffold_96'):
  peers,weight=libraries(a,mode)
  supply=(weight>CHEM).sum(1)
  bins={'0':supply==0,'1':supply==1,'2-3':(supply>=2)&(supply<=3),'4-7':(supply>=4)&(supply<=7),
      '8-11':(supply>=8)&(supply<=11),'12+':supply>=12,'any':supply>0}
  current=pick(mode,CANDIDATES)
  null=pick(mode+'_random',CANDIDATES)if mode in ('mixed','forward','source')else {}
  joint={**plain(a),**current,**{k+'_random':v for k,v in null.items()}}
  for name,r in panels.items():
   s=r.s
   tag='new_scaffold'if mode=='forward'else'identity'
   index=r.reverse[s.q].clip(min=0)
   for label,gate in bins.items():
    m=r.scope[tag]&gate[index]
    if not (m&(s.y==1)).any():continue
    r.scope['stratum']=m
    table=fast(r,'stratum',identity,joint)
    values={row['method']:row for row in table}
    q=np.unique(s.q[m]);lookup=r.reverse[q]
    for method in CANDIDATES:
     v=values[method];ref=reference(method);b=values[ref]
     changed=(joint[method][lookup]!=joint[ref][lookup])
     control=values.get(method+'_random')
     if label=='0':assert not changed.any()
     out.append(dict(panel=name,library=mode,scope=tag,band=label,method=method,base=ref,queries=len(q),
         positive=v['positive'],active=v['active'],weak=v['weak'],A=v['A'],W=v['W'],hit_change=v['A']-b['A'],
         weak_change=v['W']-b['W'],independent=b['map10'],joint=v['map10'],delta=v['map10']-b['map10'],
         randomized=None if control is None else control['map10'],changed=int(changed.any(1).sum()),heads=int(changed[:,0].sum()),
         mean_similarity=float(weight[lookup,0].mean())))
   r.scope.pop('stratum',None)
  print('support',mode,flush=True)
 return out
def verify_report(group,source):
 note=load(DESTINATION/(group+'.json'))
 assert note['source']==source
 for k,h in note['files'].items():assert sha(DESTINATION/k)==h
 return note
def main():
 p=argparse.ArgumentParser();p.add_argument('sections',nargs='*')
 opt=p.parse_args()
 source=protocol()
 a=remote(materials());panels=cohorts(a)
 DESTINATION.mkdir(exist_ok=True,parents=True)
 for g in opt.sections or ('summary','bands','paired'):
  path=DESTINATION/(g+'.json')
  if path.exists():verify_report(g,source);continue
  start=time.monotonic()
  tables=effects(a,panels)if g=='paired'else {g:{'summary':overall,'bands':by_count}[g](a,panels)}
  saved={}
  for k,data in tables.items():
   f=DESTINATION/(k+'.tsv')
   assert data;_save(f,data);saved[f.name]=sha(f)
  note=dict(source=source,files=saved,elapsed=round(time.monotonic()-start,3),proof={k:v.proof for k,v in panels.items()})
  dump(path,note)
  print(g,sha(path),note['elapsed'],flush=True)
if __name__=='__main__':main()
