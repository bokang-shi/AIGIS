"""Equal-study and study-omission checks on frozen development predictions."""
from crossed_results18 import *

def frequency(u,g):
 unique,ix,n=np.unique(g,return_inverse=True,return_counts=True)
 ix=ix.ravel();scores=np.bincount(ix,weights=u,minlength=len(n))
 return unique,ix,n,scores

def paired(s,keep,method,ref,rank,before,scope='held',boot=2400):
 """One row per distinct source/pair, equal positive-query weights per paper."""
 src=s.study;pair=s.report_pair
 unique=np.unique(np.stack([src,pair],axis=1),axis=0)
 ii=unique[:,1];good=keep[ii];ii=ii[good]
 paper=unique[good,0]
 q,t,y=s.q[ii],s.t[ii],s.y[ii]
 groups,ii2=np.unique(np.stack([paper,q],axis=1),return_inverse=True,axis=0)
 ii2=ii2.ravel()
 def evaluate(n,z,true,r):return sc._query_metrics(n,z,true,r)['map10_all']
 base,latest=[evaluate(len(groups),ii2,y,m[ii])for m in (before,rank)]
 eligible=np.isfinite(base);same(np.isfinite(latest),eligible)
 labels=groups[eligible,0];demo=groups[eligible,1]
 diff=latest[eligible]-base[eligible]
 docs,dx,dn,ds=frequency(diff,labels)
 avg=ds/dn
 comp=s.component[demo]
 cn,cf=np.unique(np.column_stack([labels,comp]),axis=0).T
 same(cn,docs)
 first=np.bincount(dx,weights=base[eligible])/dn
 last=np.bincount(dx,weights=latest[eligible])/dn
 same_avg=macro_paper(s,{'old':before,'new':rank},keep)
 assert np.isclose(first.mean(),same_avg['old'])and np.isclose(last.mean(),same_avg['new'])
 def bounds(values,group):
  return sc._cluster_boot(values[:,None],group,boot,7263)[:,0]
 lo,hi=bounds(avg,cf)
 r0,r1=[evaluate(s.n,s.q[keep],s.y[keep],m[keep])for m in (before,rank)]
 chosen=np.isfinite(r0)
 same(np.isfinite(r1),chosen);same(np.flatnonzero(chosen),np.unique(demo))
 v=np.nan_to_num(r1-r0)
 # Assign each query equally among sources of its qualifying positive reports.
 # This is for influence ranking only. Omitting a study drops the full query.
 w=np.bincount(demo,minlength=s.n)
 credit=np.bincount(dx,weights=v[demo]/w[demo],minlength=len(docs))
 assert abs(credit.sum()-v.sum())<1e-8
 strength=np.argsort(-credit,kind='stable');paper_best=docs[strength[0]]
 cmp,_,cn,cw=frequency(v[chosen],s.component[chosen]);ck=np.argsort(-cw,kind='stable')
 def sensitivity(allowed):
  active=chosen&allowed
  return (int(chosen.sum()-active.sum()),float(v[active].mean()),*bounds(v[active],s.component[active]))
 result=dict(panel=s.name,scope=scope,method=method,comparator=ref,positive=int(chosen.sum()),
    delta=float(v[chosen].mean()),papers=len(docs),components=len(cmp),published_queries=len(demo),
    studies_up=count(avg>1e-12),studies_down=count(avg< -1e-12),macro_before=first.mean(),macro_after=last.mean(),
    macro_delta=avg.mean(),macro_lo=lo,macro_hi=hi,largest_study=int(paper_best),largest_study_positive=int(dn[strength[0]]),
    largest_study_gain=credit[strength[0]]/chosen.sum(),largest_component=int(cmp[ck[0]]),largest_component_gain=cw[ck[0]]/chosen.sum())
 for k in (1,5):
  special=set(docs[strength[:k]])
  contaminated=np.isin(src,list(special))
  allowed=np.ones(s.n,bool);allowed[s.q[pair[contaminated]]]=False
  other=~np.isin(s.component,cmp[ck[:k]])
  for key,valid in [('paper',allowed),('component',other)]:
   prefix=f'omit{k}_{key}_'
   for col,val in zip(['removed','delta','lo','hi'],sensitivity(valid)):
    result[prefix+col]=val
 return result

def review(name,receipt,contrasts):
 s,z,_=panel(name,False)
 held=s.scopes['held_only']
 base=sc._pair_rank(z['original'],s.q,s.t)
 rankings={PRE:base};output=[]
 for mode in SCENARIOS:
  main=np.empty_like(z['original']);syn=main.copy();valid=np.zeros(s.n,bool)
  for cf in range(5):
   entry=receipt[(receipt.panel==name)&(receipt['mode']==mode)&(receipt.query_fold==cf)]
   path=BASE/f'remote/publication/results/colder/{name}/{mode}/pred{cf}.npz'
   assert len(entry)==1 and sha(path)==entry.iloc[0].output
   data=load(path,'index','joint_evidence','synchronous','valid')
   ix=data['index'];same(ix,np.flatnonzero(z['fold']==cf))
   main[ix]=data['joint_evidence'];syn[ix]=data['synchronous'];valid[ix]=data['valid']
  verify_slots(main,z['original'],z['ids'],s.direct)
  verify_slots(syn,z['original'],z['ids'],s.direct)
  rankings[mode]=sc._pair_rank(main,s.q,s.t);rankings[mode+'_same']=sc._pair_rank(syn,s.q,s.t)
  tests=[('held',held,mode,PRE)]
  if mode in ('sequence','family'):
   tests+=[('synchronous',held&valid[s.q],mode+'_same',x)for x in (PRE,mode)]
   tests+=[('held',held,mode,'chemistry')]
  if mode=='family':
   tests+=[('both_banks',masks(s)['both_banks_unseen'],mode,PRE),('coactive',dual_active(s),mode,PRE)]
  for scope,keep,tag,ref in tests:
   d=paired(s,keep,tag,ref,rankings[tag],rankings[ref],scope)
   baseline=contrasts[(contrasts.panel==name)&(contrasts.method==tag)&(contrasts.comparator==ref)&(contrasts.scope==scope)]
   assert len(baseline)==1 and int(baseline.iloc[0].positive_queries)==d['positive']
   assert abs(baseline.iloc[0].delta-d['delta'])<1e-12
   output.append(d)
  stamp(name,mode,'tested',len(tests))
 return output
def main():
 full=CROSS/'full';note=jsonread(full/'checks.json')
 assert note['full']and note['features_rechecked']and note['guard']==GATE_SHA and note['axis']==FULL
 assert note['code']==sha(H/'crossed_results18.py')
 for key in ('receipts','contrasts'):assert note['outputs'][key]==sha(full/(key+'.tsv'))
 receipt=table(full/'receipts.tsv');contrasts=table(full/'contrasts.tsv');rows=[]
 for name in HELD:rows+=review(name,receipt,contrasts)
 out=H/'crossed_study.tsv';sc._save(out,rows)
 logjson(H/'crossed_study_sources.json',dict(inputs=sha(full/'checks.json'),code=sha(Path(__file__)),output=sha(out),
    bootstrap=2400,rows=len(rows),axis=FULL,guard=GATE_SHA))
 stamp('Study-level verification',len(rows))
if __name__=='__main__':main()
