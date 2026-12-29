"""Read-only independent checks on paired allocations for approved development panels.

Usage: python -B staged_audit18.py --strict
Rebuilds no predictions, queries or labels. Requires the approved dated receptors
and signed decision files. Output paths are separate from the parent analysis.
"""
from staged_rules18 import *
import staged_exposures18 as exposures
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import math
DEST=OUT/'staged_audit'
SEED=34791
PRIMARY=lambda name:'identity'if name in OFF else 'all'
PAIR=((TEST,'receiver'),(TEST,'preserve_full_high_both'),(TEST,'cap3'),(TEST,'tail3'),
      (TEST,'direct_only'),('preserve_full_high_both','receiver'),('cap3','preserve_full_high_both'),
      ('tail3','cap3'),('cap3','direct_only'),
      ('union_chosen','direct_union'),('union_chosen','union_tail3'),('union_chosen','union_tail1'),
      ('union_chosen','chosen'),('union_chosen','preserve_full_high_both'),('union_chosen','tail3'),
      ('union_chosen','receiver'),('union_chosen','chemical_sharp_same_seats'),
      ('union_chosen','direct_union_same_seats'),('union_reach','union_chosen'),
      ('direct_union','direct_only'),('direct_union','chemical_sharp'),('chemical_sharp','direct_only'))
FAMILIES=('active_rate','weak_rate','map_all','hit1','recall10','direct_rate','transfer_rate')
def safe(n,d):return float(n/d)if d else np.nan
def count(x):return int(np.count_nonzero(x))
def inverse(k):return np.unique(k,return_inverse=True)[1].ravel().astype('i4')
def level(n,key,wt=None):return np.bincount(key,weights=wt,minlength=n)
def aggregate(g,values):
 return np.column_stack([np.bincount(g,weights=v)for v in values.T])
def stable_ratio(a,b):
 return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=b>0)
def links(n,cases,docs,scaffold):
 """Co-cluster queries sharing any source document or scaffold transitively."""
 q=np.r_[np.arange(n),cases]
 sc=inverse(scaffold);d=inverse(docs)+sc.max()+1
 c=np.r_[sc,d]+n
 n_all=c.max()+1
 adj=csr_matrix((np.ones(len(q),bool),(q,c)),shape=(n_all,n_all))
 _,idx=connected_components(adj,directed=False)
 return idx[:n]
def study_weight(rp,n):
 return 1./level(n,rp)[rp]
def dual_active(s):
 """Restrict to pairs evidenced in a paper with both direct and held positive."""
 p=s.report_pair
 d=s.direct[s.t[p]];a=s.y[p]==1
 key=sc._groups(s.study,s.q[p])
 both=(np.bincount(key,weights=d&a)>0)&(np.bincount(key,weights=(~d)&a)>0)
 return level(len(s.y),p[both[key]])>0
def morphology(s):
 """Describe evidence density with thresholds fixed independently of returns."""
 _,axis,meta,_=assets()
 tr=s.train
 ligand=meta['i'][tr];target=axis['legacy_to_row'][meta['t'][tr]]
 key=np.unique(ligand.astype('i8')*AXIS+target)
 support=level(AXIS,key%AXIS)
 assert np.array_equal(support>0,s.direct)
 d=s.direct[s.t]
 c=support[s.t]
 info={}
 if s.name in HELD:info['same_study_positive']=dual_active(s)
 if d.any():
  info.update(direct_low=(d&(c<=20)),direct_mid=(d&(c>20)&(c<=200)),direct_high=(d&(c>200)))
 if not d.all():
  primary=s.scopes[PRIMARY(s.name)]
  freq=level(AXIS,s.t[(~d)&primary&(s.y==1)])[s.t]
  info.update(transfer_rare=(primary&~d&(freq>0)&(freq<=5)),transfer_common=(primary&~d&(freq>5)))
 return {k:m for k,m in info.items()if m.any()}
def contributions(n,q,z,win,pos):
 """Contribution from each measured active to the all-positive denominator AP."""
 m=np.zeros((n,10),'i1');u=q[win];k=z[win]-1
 m[u,k]=1
 out=np.zeros(q.shape)
 out[win]=np.cumsum(m,axis=1)[u,k]/((k+1)*pos[u])
 return out
def group(s,lbl,pair,orders,ranks):
 q=s.q[pair];t=s.t[pair];y=s.y[pair];n=s.n
 known=s.direct[t];active=y==1;weak=~active
 assert active.any() or weak.any()
 direct=known&active;held=~known&active
 direct_weak=known&weak;held_weak=~known&weak
 judged=level(n,q)>0
 use=judged if lbl not in ['all','date']else np.ones(n,bool)
 assert use[q].all()
 has=level(n,q[active])>0
 pos=level(n,q[active]);neg=level(n,q[weak])
 target_pos=level(AXIS,t[active]);has_a=target_pos>0
 pick=np.flatnonzero(pair)
 rpkeep=pair[s.report_pair];rp=np.searchsorted(pick,s.report_pair[rpkeep])
 study=s.study[rpkeep]
 # Deduplicate reports by (pair, source) before splitting an overlap's unit mass.
 _,u=np.unique(sc._groups(rp,study),return_index=True);rp=rp[u];study=study[u]
 assert len(np.unique(rp))==len(q)
 study_id=inverse(study);mass=study_weight(rp,len(q))
 n_study=int(study_id.max())+1
 assert np.isclose(mass.sum(),len(q))
 nm=s.name
 base=dict(panel=nm,scope=lbl,queries=count(use),with_measure=count(judged),with_active=count(has),studies=n_study,
  scaffolds=len(np.unique(s.scaffold[use])),proteins=len(np.unique(t)),active_proteins=count(has_a),
  A=count(active),W=count(weak),D_A=count(direct),D_W=count(direct_weak),T_A=count(held),T_W=count(held_weak))
 host=level(n,q[direct]);trans=level(n,q[held])
 num={};summary=[];stats={}
 for method,order in orders.items():
  z=ranks[method][pair]
  v=sc._query_metrics(n,q,y,z)
  hit=z!=0;win=hit&active;wret=hit&weak
  assert count(win)==int(v['hits'].sum()) and count(wret)==int(v['weak'].sum())
  assert np.array_equal(v['active'],pos)
  h=level(AXIS,t[win]);w=level(AXIS,t[wret])
  rate=stable_ratio(h,target_pos)
  ds=s.direct[order[use]];legacy=s.legacy[order[use]]
  direct_ret=level(n,q[hit&direct]);held_ret=level(n,q[hit&held])
  assert np.array_equal(direct_ret+held_ret,v['hits'])
  perstudy=level(n_study,study_id,mass*win[rp])
  sourceA=level(n_study,study_id,mass*active[rp])
  assert np.isclose(perstudy.sum(),count(win))
  credit=contributions(n,q,z,win,pos)
  assert np.allclose(level(n,q,credit),np.nan_to_num(v['map10_all']))
  stats[method]=dict(hit=hit,win=win,wret=wret,studies=perstudy,proteins=h,credit=credit,
    ap=v['map10_all'],recall=v['recall10'],hit1=v['hit1'])
  num[method]=np.column_stack((v['hits'],v['weak'],np.nan_to_num(v['map10_all']),np.nan_to_num(v['hit1']),
    np.nan_to_num(v['recall10']),direct_ret,held_ret))
  record=dict(**base,policy=method,A10=count(win),W10=count(wret),D_A10=count(hit&direct),D_W10=count(hit&direct_weak),
    T_A10=count(hit&held),T_W10=count(hit&held_weak),unmeasured=10*count(use)-count(hit),
    D_slots=count(ds),T_slots=count(~ds),new_slots=count(~legacy),new_top1=count(~legacy[:,0]),
    transfer_top1=count(~ds[:,0]),A_rate=safe(count(win),count(active)),W_rate=safe(count(wret),count(weak)),
    macro_protein_A=safe(float(np.nansum(rate)),count(has_a)),
    macro_study_A=safe(float(stable_ratio(perstudy,sourceA)[sourceA>0].sum()),count(sourceA>0)),
    macro_scaffold_AP=sc._weighted_mean(v['map10_all'][has],s.scaffold[has])if has.any()else np.nan,
    map_all=sc._avg(v['map10_all'][has]),map_capped=sc._avg(v['map10'][has]),hit1=sc._avg(v['hit1'][has]),
    recall10=sc._avg(v['recall10'][has]),active_proteins_hit=count(h),weak_proteins_hit=count(w),
    papers_hit=count(perstudy),largest_protein_share=safe(int(h.max()),count(win)),
    largest_study_share=safe(float(perstudy.max()),count(win)))
  summary.append(record)
 den=np.column_stack((pos,neg,has,has,has,host,trans)).astype('i8')
 return dict(meta=base,use=use,stats=stats,num=num,den=den,summary=summary,t=t,y=y,q=q,known=known,
    documents=study,paper=study_id,mass=mass,rp=rp)
def highimpact(a,b,g):
 win=a['win']&~b['win'];lost=b['win']&~a['win']
 add=a['wret']&~b['wret'];drop=b['wret']&~a['wret']
 dg=g['known'];r=g['rp'];x=g['mass']
 art=level(AXIS,g['t'][win]);pub=level(g['meta']['studies'],g['paper'],x*win[r])
 assert np.isclose(pub.sum(),count(win))
 out=dict(gain_A=count(win),loss_A=count(lost),gain_W=count(add),loss_W=count(drop),
  direct_gain_A=count(win&dg),direct_loss_A=count(lost&dg),transfer_gain_A=count(win&~dg),transfer_loss_A=count(lost&~dg),
  direct_gain_W=count(add&dg),direct_loss_W=count(drop&dg),transfer_gain_W=count(add&~dg),transfer_loss_W=count(drop&~dg),
  gain_proteins=count(art),gain_papers=count(pub),largest_gain_protein=safe(int(art.max()),count(win)),
  largest_gain_source=safe(float(pub.max()),count(win)))
 for name,key in [('protein','proteins'),('source','studies')]:
  effect=a[key]-b[key]
  out.update({name+'_positive':count(effect>1e-9),name+'_negative':count(effect< -1e-9),
   name+'_min_loo':float(effect.sum()-effect.max()),name+'_max_loo':float(effect.sum()-effect.min())})
 ap=a['ap']-b['ap']
 common=a['win']&b['win']
 n=count(np.isfinite(ap));delta=a['credit']-b['credit']
 total=0.
 for k,role in [('D',dg),('T',~dg)]:
  for what,v in [('entry',win),('exit',lost),('shared',common)]:
   mass=float(delta[role&v].sum())
   out[k+'_AP_'+what]=safe(mass,n)
   total+=mass
 assert np.isclose(total,np.nansum(ap),atol=1.e-9)
 return dict(**out,A10=count(win)-count(lost),W10=count(add)-count(drop),query_AP_better=count(ap>1.e-12),
  query_AP_lower=count(ap< -1e-12))

def contributor_table(s,g,comparisons):
 """Macroscopic change by target or paper, no per-query scores."""
 visible={('chosen','receiver'),('chosen','cap3'),('chosen','tail3'),('union_chosen','chosen'),
   ('union_chosen','direct_union'),('union_chosen','receiver'),('union_chosen','union_tail3'),
   ('preserve_full_high_both','receiver'),('direct_union','chemical_sharp'),('direct_union','direct_only')}
 out=[]
 _,axis,_,_=assets()
 t=g['t'];u=g['paper'];p=g['rp'];mass=g['mass'];scope=g['meta']['scope']
 labels=np.unique(g['documents'])
 index=[('accession',t,axis['acc'],np.ones(len(t)),slice(None)),
        ('study',u,labels,mass,p)]
 for dimension,group,keys,weight,pick in index:
  def roll(mask):
   return level(len(keys),group,mask[pick]*weight)
  a=roll(g['y']==1);w=roll(g['y']==0)
  agg={k:(roll(z['win']),roll(z['wret']))for k,z in g['stats'].items()}
  for k,v in comparisons:
   if (k,v)not in visible:continue
   pa,pw=agg[k];ca,cw=agg[v]
   effect_a=pa-ca;effect_w=pw-cw
   use=(np.abs(effect_a)>1.e-10)|(np.abs(effect_w)>1.e-10)
   for ix in np.flatnonzero(use):
    out.append(dict(panel=s.name,scope=scope,dimension=dimension,identity=str(keys[ix]),
      direct=(int(s.direct[ix])if dimension=='accession'else ''),method=k,comparator=v,
      A=a[ix],W=w[ix],A10=pa[ix],W10=pw[ix],base_A10=ca[ix],base_W10=cw[ix],
      delta_A10=effect_a[ix],delta_W10=effect_w[ix]))
 return out
def conditional_sign(effects,draws=16384,seed=SEED):
 """Two-sided conditional block sign flip. Exact for up to 16 nonzero blocks."""
 x=np.asarray(effects,dtype='f8')
 x=x[np.abs(x)>1.e-12]
 k=len(x)
 if k==0:return 1.,0
 threshold=abs(x.sum())-1.e-10*max(1.,np.abs(x).sum())
 rng=np.random.default_rng(seed);exact=k<=16
 m=(1<<k)if exact else draws
 step=max(1,min(512,1200000//k));exceed=0
 for i in range(0,m,step):
  size=min(m-i,step)
  if exact:flips=((np.arange(i,i+size)[:,None]>>np.arange(k))&1)
  else:flips=rng.integers(2,size=(size,k),dtype='i1')
  exceed+=count(np.abs((1.-2.*flips)@x)>=threshold)
 return (exceed/m if exact else (exceed+1.)/(m+1.)),k
def holm(records):
 """Familywise adjustment for each stated primary AP family."""
 idx=[i for i,r in enumerate(records) if 'p_raw'in r and math.isfinite(r['p_raw'])]
 idx.sort(key=lambda i:records[i]['p_raw']);m=len(idx);p=0.
 for j,i in enumerate(idx):
  p=min(1.,max(p,(m-j)*records[i]['p_raw']))
  records[i].update(holm=p,tests=m)
def paired_boot(g,cluster,methods,B=2000,seed=SEED):
 """Uniform block bootstrap of differences in ratio-of-totals (shared denominators)."""
 ok=g['use'];codes=inverse(cluster[ok]);k=int(codes.max()+1)
 d=aggregate(codes,g['den'][ok])
 m=len(FAMILIES)
 z=aggregate(codes,np.column_stack([g['num'][name][ok]for name in methods]))
 z=z.reshape(k,len(methods),m)
 assert np.all((z>=0)&(z<=d[:,None,:]+1e-7))
 if B<=0 or k<2:return z,d,None,k
 rng=np.random.default_rng(seed);draw=np.empty((B,len(methods),m))
 step=max(1,min(256,800000//k))
 mat=np.column_stack((d,z.reshape(k,-1)))
 for i in range(0,B,step):
  size=min(B-i,step)
  idx=rng.integers(k,size=(size,k),dtype='i4')
  wt=np.bincount((idx+k*np.arange(size)[:,None]).ravel(),minlength=size*k).reshape(size,k)
  scores=wt@mat
  draw[i:i+size]=stable_ratio(scores[:,m:].reshape(size,len(methods),m),scores[:,None,:m])
 return z,d,draw,k
def paired(s,g,pairs,scope,B,ci,sign,seed):
 meta=g['meta'];out=[];unc=[];methods=list(dict.fromkeys([x for pair in pairs for x in pair]))
 for a,b in pairs:
  delta=g['num'][a].sum(0)-g['num'][b].sum(0)
  eff=stable_ratio(delta,g['den'].sum(0))
  h=highimpact(g['stats'][a],g['stats'][b],g)
  assert h['A10']==delta[0] and h['W10']==delta[1]
  out.append(dict(panel=s.name,scope=scope,method=a,comparator=b,**h,**dict(zip(FAMILIES,eff))))
 if not ci:return out,unc
 components=s.component if s.name in HELD else links(s.n,g['q'][g['rp']],g['documents'],s.scaffold)
 cluster={'scaffold':s.scaffold,'component':components}
 for kind,idx in cluster.items():
  z,d,samples,m=paired_boot(g,idx,methods,B,seed+(kind=='scaffold'))
  for i,(a,b)in enumerate(pairs):
   x=methods.index(a);y=methods.index(b)
   diff=z[:,x]-z[:,y]
   for col,key in enumerate(FAMILIES):
    if d[:,col].sum()==0:continue
    pos=d[:,col]>0
    ns=int(d[:,col].sum())
    value=diff[:,col].sum()/ns
    assert np.isclose(out[i][key],value,rtol=1.e-10,atol=1.e-10)
    ci0=ci1=np.nan;boot_n=0
    if samples is not None:
     data=samples[:,x,col]-samples[:,y,col]
     data=data[np.isfinite(data)];boot_n=len(data)
     if len(data)>=.9*B and count(pos)>=2:ci0,ci1=np.quantile(data,[.025,.975])
    shift=diff[pos,col]
    loo=stable_ratio(shift.sum()-shift,ns-d[pos,col])
    mean=shift.sum()/ns
    signal=dict(panel=s.name,scope=scope,method=a,comparator=b,metric=key,block=kind,total_blocks=m,
      eligible_blocks=count(pos),max_share=float(np.max(d[:,col])/ns),denominator=ns,estimate=float(mean),
      lo=float(ci0),hi=float(ci1),boot_n=boot_n,positive_blocks=count(shift>1.e-12),negative_blocks=count(shift< -1.e-12),
      loo_min=float(np.nanmin(loo))if len(shift)>1 else np.nan,loo_max=float(np.nanmax(loo))if len(shift)>1 else np.nan)
    if sign and kind=='component' and key=='map_all' and a in (TEST,'union_chosen'):
     p,k=conditional_sign(shift,seed=seed+i)
     signal.update(p_raw=p,informative_blocks=k)
    unc.append(signal)
 return out,unc
def fold_metrics(s,g):
 out=[]
 for label in np.unique(s.fold):
  use=(s.fold==label)&g['use']
  den=g['den'][use].sum(0)
  if not den.sum():continue
  for k,values in g['num'].items():
   score=values[use].sum(0)
   out.append(dict(panel=s.name,scope=g['meta']['scope'],fold=int(label),policy=k,
    queries=count(use),actives=int(den[0]),weak=int(den[1]),positive_queries=int(den[2]),A10=int(score[0]),W10=int(score[1]),
    direct_A10=int(score[5]),transfer_A10=int(score[6]),**dict(zip(FAMILIES,stable_ratio(score,den)))))
 return out
def out_dir(c):
 if c.name in ('','..'):raise ValueError(c)
 c.mkdir(parents=True,exist_ok=True);return c
def write_out(c,records):
 for key,rows in records.items():
  if rows:sc._save(c/(key+'.tsv'),rows)
def report(s,orders,B=2000,seed=SEED):
 ranks={k:sc._pair_rank(v,s.q,s.t)for k,v in orders.items()}
 records={k:[]for k in ('scores','contrasts','uncertainty','folds','contributors')}
 comparisons=[(a,b)for a,b in PAIR if a in orders and b in orders]
 for scope,mask in (s.scopes|morphology(s)|exposures.panels(s)).items():
  if not mask.any():continue
  cohort=group(s,scope,mask,orders,ranks)
  records['scores']+=cohort['summary']
  primary=(scope==PRIMARY(s.name))
  if primary or scope in ('exclude_grant','novel_focus','same_study_positive'):
   records['contributors']+=contributor_table(s,cohort,comparisons)
  useci=B>0 and (primary or scope in ('same_study_positive','both_positive','novel_focus','exclude_grant','held_only','both_banks_unseen','both_banks_positive','cross_bank_clean','absent_and_novel'))
  if s.name in HELD and (primary or useci):records['folds']+=fold_metrics(s,cohort)
  pairs,ci=paired(s,cohort,comparisons,scope,B,useci,primary,seed+PANELS.index(s.name)*53)
  records['contrasts']+=pairs;records['uncertainty']+=ci
 return records
def run(panels,strict=False,folder='staged',options=MAIN,B=2000,seed=SEED,fixed=False,dest=None):
 if len(set(panels))!=len(panels) or not set(panels)<=set(PANELS):raise ValueError('non-development or duplicate panel')
 if folder not in ['staged']:raise ValueError('unknown publication source')
 dest=out_dir(dest or (DEST/('fixed' if fixed else folder)))
 missing=[];receipts=[];results={};available=[]
 checked={}
 if set(panels)&set(HELD):
  checked={k:build(k)for k in HELD}
  check=split_checks(*checked.values());sc._save(dest/'isolation.tsv',check)
 for name in panels:
  if not (PUB/f'journal/{"seats"if fixed else folder}_{name}.json').is_file():
   missing.append(name);continue
  s=checked[name]if name in checked else build(name)
  if fixed: orders,meta=verify_seats(s)
  else: orders,meta=predictions(s,folder,options)
  receipts.append({**s.details,**meta,'policies':list(orders)});available.append(name)
  per=report(s,orders,B,seed)
  for key,rows in per.items():results.setdefault(key,[]).extend(rows)
  main=[x for x in per['scores']if x['scope']==PRIMARY(name)]
  stamp(name,[(x['policy'],x['A10'],x['W10'],round(x['map_all'],6))for x in main if x['policy']in BASELINES+('direct_union','union_chosen','union_tail3')])
 if missing and strict:raise FileNotFoundError('uncompleted journals '+str(missing))
 if not available:
  stamp('no completed decision files',missing);return
 holm(results['uncertainty'])
 write_out(dest,results)
 logjson(dest/'audit.json',dict(scope='development',source=folder,policies=list(FIX if fixed else options),
   axis=FULL,guard=GATE_SHA,available=available,missing=missing,requested=list(panels),
   receipts=receipts,bootstrap=B,seed=seed,code={p:sha(H/p)for p in
   ['staged_inputs18.py','staged_rules18.py','staged_audit18.py','staged_exposures18.py','admitted18.py','score18.py']},
   files={k:sha(dest/(k+'.tsv'))for k,v in results.items()if v}))
 stamp('saved',dest,'missing',missing)
 return results
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('names',nargs='*');ap.add_argument('--strict',action='store_true')
 ap.add_argument('--fixed',action='store_true');ap.add_argument('--boot',type=int,default=2000)
 ap.add_argument('--alt',action='store_true');ap.add_argument('--dest',type=Path)
 opt=ap.parse_args()
 run(opt.names or PANELS,strict=opt.strict,options=MAIN+ALT+tuple('union_'+k for k in ALT if k not in ('reorder','protected','priority','reach')) if opt.alt else MAIN,
   B=opt.boot,fixed=opt.fixed,dest=opt.dest)
