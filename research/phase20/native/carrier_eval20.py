"""Post-issue scoring on the original role-zero development population only.

No model is loaded and no update to a predictor is possible here.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,os,re,json,sys,csv
import numpy as np
from scipy.stats import t as student
from scipy.special import expit
from contract20 import check,sha,need,durable
from roster20 import LATER,PLATE
from carrier_probe20 import FRAME
from carrier_live20 import COLUMNS
from carrier20 import c,destination

def population():
    with np.load(check(c.XX/'inputs/native/alignA/rows.npz',FRAME),allow_pickle=False)as f:
        approved=np.sort(f['rows'])
    with np.load(check(c.OLDIN/'profiles/late_inputs.npz',PLATE),allow_pickle=False)as f:
        eligible=f['eligible'];rows=f['q'][f['fold']==0]
    need(15874 not in approved and len(approved)==4581 and len(eligible)==2117,'Unsupported roster')
    c.eq(approved,rows)
    path=Path(os.environ['BEN'])/'inputs/bank_later.npz'
    with np.load(check(path,LATER),allow_pickle=False)as f:
        keep=(f['fold']==0)
        need(keep[15874] and keep.sum()==4582,'Blocked role check')
        keep[15874]=False
        c.eq(np.flatnonzero(keep),rows)
        c.eq(np.flatnonzero(f['ok']),eligible)
        y=np.zeros((len(rows),len(f['ok'])),'i1')
        for key,sign in [('pos',1),('neg',-1)]:
            q,t=divmod(f[key],y.shape[1])
            t=t[keep[q]];q=np.searchsorted(rows,q[keep[q]])
            need(not np.any(y[q,t])and f['ok'][t].all(),'Conflicting or ineligible measurement')
            y[q,t]=sign
        group=f['groups'][rows]
        hard=f['distant'][rows]
        publication=f['article'][rows]
    return SimpleNamespace(q=rows,y=y,g=group,eligible=eligible,n=(y>0).sum(1),w=(y<0).sum(1),
                           hard=hard.astype(bool),publication=publication.astype(bool))

def interval(x,g):
    """Phase XVIII group sandwich, two-sided t interval on paired means."""
    need(np.isfinite(x).all()and len(x)==len(g)and len(g)>0,'Invalid paired sample')
    mu=float(x.mean())
    _,idx=np.unique(g,return_inverse=True)
    j=idx.ravel();size=np.bincount(j)
    mass=np.bincount(j,weights=x)
    k=len(mass)
    d=mass-mu*size
    h=float(student.ppf(.975,k-1)*np.linalg.norm(d)/len(x)*np.sqrt(k/(k-1)))if k>1 else None
    omit=(x.sum()-mass)/(len(x)-size)if k>1 else np.array([mu])
    return dict(mean=mu,low=mu-h if h is not None else None,high=mu+h if h is not None else None,
                groups=k,helped=int((mass>1.e-10).sum()),hurt=int((mass< -1.e-10).sum()),
                without_largest=float(omit[size.argmax()]),minimum_omission=float(omit.min()),
                maximum_omission=float(omit.max()))

def measures(x,rank):
    n=len(x.q)
    need(rank.ndim==2 and rank.shape[0]==n and rank.shape[1]>=10 and rank.dtype.kind in 'iu' and
         np.isin(rank,x.eligible).all() and np.all(np.diff(np.sort(rank,1),axis=1)>0),'Invalid receptor order')
    hit=x.y[np.arange(n)[:,None],rank]
    y=hit[:,:10]
    a=y>0;w=y<0
    count=a.sum(1);weak=w.sum(1)
    ap=(a*a.cumsum(1)/np.arange(1,11)).sum(1)/np.maximum(1,x.n)
    win=(a*(x.w[:,None]-w.cumsum(1))).sum(1)
    tie=(x.n-count)*(x.w-weak)
    preference=(win+.5*tie)/np.maximum(1,x.n*x.w)
    return dict(ap=ap,a1=a[:,0].astype('i4'),w1=w[:,0].astype('i4'),a10=count,w10=weak,
                pref=preference,any_a=(count>0).astype('i4'),recall=count/np.maximum(1,x.n),
                reachable=(hit>0).sum(1),leader=y[:,0],new=np.minimum(1,count))

def summary(x,m,sub):
    pos=sub&(x.n>0);both=pos&(x.w>0)
    avg=lambda k,m1:float(m[k][m1].mean()) if m1.any() else None
    total=lambda k:int(m[k][sub].sum())
    return dict(n=int(sub.sum()),positive_n=int(pos.sum()),mixed_n=int(both.sum()),
          groups=len(np.unique(x.g[sub])),reported_active=int(x.n[sub].sum()),reported_weak=int(x.w[sub].sum()),
          ap_sum=float(m['ap'][pos].sum()),map10=avg('ap',pos),hit1=avg('a1',pos),
          recall=avg('recall',pos),pair_preference=avg('pref',both),
          active1=total('a1'),weak1=total('w1'),unmeasured1=int(sub.sum()-total('a1')-total('w1')),
          active10=total('a10'),weak10=total('w10'),unmeasured10=int(10*sub.sum()-total('a10')-total('w10')),
          covered_queries=total('any_a'),reachable=total('reachable'))

def compare(x,rank,base,m,b):
    pos=x.n>0;both=pos&(x.w>0)
    delta={}
    for key in ('ap','a1','w1','a10','w10','pref'):
        ix=both if key=='pref' else pos if key=='ap'else np.ones(len(pos),bool)
        delta[key]=interval((m[key]-b[key])[ix],x.g[ix])
    leader=m['leader'];old=b['leader']
    moved=(rank[:,:10]!=base[:,:10]).any(1)
    changes=np.zeros((3,3),'i4')
    np.add.at(changes,(old+1,leader+1),1)
    return dict(changed_lists=int(moved.sum()),affected_groups=len(np.unique(x.g[moved])),
            changed_leader=int(np.sum(rank[:,0]!=base[:,0])),
            changed_sets=int((np.sort(rank[:,:10],1)!=np.sort(base[:,:10],1)).any(1).sum()),
            old_new_weak_unmeasured_active=changes.tolist(),paired=delta)

def discrimination(x,raw):
    ix,j=np.nonzero(x.y[:,x.eligible])
    sign=x.y[ix,x.eligible[j]]
    both=np.flatnonzero((x.n>0)&(x.w>0))
    out={}
    for mode in ('assigned','permuted','presence','reports'):
        v=raw[mode+'_sign']
        need(v.shape==(len(x.q),len(x.eligible))and np.isfinite(v).all(),'Bad response shape')
        r=v[ix,j].astype('f8')
        hit=sign>0
        pairs=[]
        for q in both:
            a=r[(ix==q)&hit]
            w=r[(ix==q)&~hit]
            d=a[:,None]-w[None,:]
            pairs.append(float(((d>0)+.5*(d==0)).mean()))
        out[mode]=dict(n=len(r),mixed=len(both),negative_log_likelihood=float(np.logaddexp(0.,-sign*r).mean()),
             brier=float(np.mean((expit(r)-hit)**2)),mean_within_query_auc=float(np.mean(pairs)),pairs=pairs)
    comp=interval(np.asarray(out['assigned']['pairs'])-out['permuted']['pairs'],x.g[both])
    for info in out.values():info.pop('pairs')
    return dict(summary=out,signed_over_reassignment=comp)

def panels(x):
    return dict(all=np.ones(len(x.q),bool),single=x.n==1,multiple=x.n>1,weak_only=(x.n==0)&(x.w>0),
                distant=x.hard,proximal=~x.hard,article=x.publication,other_source=~x.publication)

def evaluate(source,pin):
    root=c.XX/'results/native'
    need(re.fullmatch(r'nClean[A-Z][a-zA-Z0-9]*/[a-f0-9]{16}/[0-9]+\.pbs-8',source),'Unsafe source')
    src=root/source
    record=c.note(src/'summary.json',pin)
    need(record['rows']==4581 and record['used_labels']==0 and record['role']==0 and
         record['width']==128 and tuple(record['terms'])==COLUMNS,'Incomplete issue')
    ranks=c.read(c.pin(src/'orders.npz',record['orders']))
    logits=np.load(c.pin(src/'logits.npz',record['logits']),allow_pickle=False)
    x=population()
    for f in (ranks,logits):
        c.eq(f['q'],x.q);c.eq(f['eligible'],x.eligible)
    metric={k:measures(x,ranks[k])for k in COLUMNS}
    table=[]
    for name,m in metric.items():
        for scope,sub in panels(x).items():table.append(dict(name=name,scope=scope,**summary(x,m,sub)))
    comparisons={}
    for top,base in [('assigned','permuted'),('assigned','presence'),('assigned','first_positive'),
                     ('reports','presence'),('conditional_assigned','conditional_permuted'),
                     ('conditional_assigned','reports'),('mixture','shuffled_mixture'),
                     ('mixture','assigned')]:
        comparisons[top+'_over_'+base]=compare(x,ranks[top],ranks[base],metric[top],metric[base])
    signed=discrimination(x,logits)
    dest=destination()
    with (dest/'aggregate.tsv').open('x',encoding='utf8',newline='')as stream:
        w=csv.DictWriter(stream,fieldnames=list(table[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(table)
    receipt=dict(source=pin,readout=sha(__file__),roster=PLATE,labels=LATER,
                 omitted_role=0,excluded_count=1,training='nonzero roles, no old nominations',
                 rows=4581,independent_validation=False,aggregate=sha(dest/'aggregate.tsv'),
                 contrasts=comparisons,conditional=signed)
    durable(dest/'summary.json',receipt)
    c.log('PASS',sha(dest/'summary.json'),receipt['aggregate'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('pin')
    opt=p.parse_args()
    evaluate(opt.source,opt.pin)

