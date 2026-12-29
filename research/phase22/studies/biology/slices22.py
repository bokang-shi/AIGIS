"""Pair-level resolution of the published aggregate development contrasts."""
from pathlib import Path
import os,sys,csv,gzip
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
from cohort22 import BASE,N,T,THREADS,FAST,sha,load,signed,note,log
from survey22 import PINS
from join_read22 import read
from assessment22 import observations,write
PLAN=Path(__file__).with_name('SLICES.md')
SURVEY='22d00628351f397d6ba7d88f14c29b1054daa0ddd384959cd5b0cbe95981816f'
PEER='52ed14741f88f31e9054f99da0efbbbdfef8d470a08795a4949130166ae00f5e'
ASSAY='126db7e6e61482d094066af34515b5b482609e71c8794844feac1c1228f16a0f'
def orders():
    m=BASE/'bSurveyA';j=BASE/'bJReadB'
    molecular=signed(m/'verified.json',SURVEY);joint=signed(j/'verified.json',PEER)
    proof=signed(m/'issued.json',molecular['issued']);r=signed(j/'issued.json',joint['issued'])
    assert not proof['labels']and not r['labels']
    keep='direct biology matched full full.placement full_control functional functional.placement family annotation domain seq esm panel augmented'.split()
    x=load(m/'orders.npz',proof['rankings'],keep+['q','axis','fold'])
    q=x.pop('q');axis=x.pop('axis');fold=x.pop('fold')
    j,q2,a2,f2,_=read('bJoinB',r['receipts'],'official')
    for aa,bb in [(q,q2),(axis,a2),(fold,f2)]:np.testing.assert_array_equal(aa,bb)
    ans={k:axis[x[k][:,:10]]for k in keep}
    for kind,source in {'chem':'direct__chem__direct','aligned':'full__protein__full',
              'misplaced':'full.placement__reassign__full.placement','fixed':'full__chem__full',
              'protein':'biology__protein__biology'}.items():
        ans['joint_'+kind]=j[source]
    for method in ('direct','full','biology','matched'):
        np.testing.assert_array_equal(ans[method],j[method])
    return ans,x['direct'][:,:96],q,axis,fold
def endpoints(q,t,y):
    file=Path(os.environ['BEN'])/'inputs/dev_records.tsv.gz'
    assert sha(file)==ASSAY
    pool=defaultdict(set)
    with gzip.open(file,'rt')as src:
        for row in csv.DictReader(src,delimiter='\t'):
            key=int(row['q']),int(row['t']),int(row['y'])
            assert (int(row['e'])==1)==(row['ep']=='IC50')
            pool[key].add(row['ep']if int(row['n_ep'])==1 else 'mixed')
    uses=[pool[i,j,int(k>0)]for i,j,k in zip(q,t,y)]
    assert all(uses)
    return np.asarray([next(iter(x))if len(x)==1 else 'mixed'for x in uses])
def masks(q,axis,p,b,base,direct):
    rows,cols=np.where(p.y[:,axis]!=0)
    y=p.y[rows,axis[cols]]
    assert len(rows)==31224 and (y>0).sum()==18125
    idx=axis[cols]
    signed_targets=p.y[rows,idx]
    assert np.array_equal(signed_targets,y)
    panels=[];breaks=[]
    def add(key,x):
        assert len(x)==len(rows)
        for name in np.unique(x):
            panels.append((key,str(name),x==name))
    def thirds(key,x):
        assert np.isfinite(x).all()
        v,w=np.quantile(x,[1/3,2/3])
        breaks.append(dict(statistic=key,low_max=float(v),middle_max=float(w),minimum=float(x.min()),maximum=float(x.max())))
        add(key,np.where(x<=v,'low',np.where(x<=w,'middle','high')))
    panels.append(('population','all',np.ones(len(y),bool)))
    add('support',b['support'][idx])
    add('family',b['family'][idx])
    add('endpoint',endpoints(q[rows],idx,y))
    add('similarity',np.select([b['sim'][q[rows]]<v for v in (.35,.50,.75)],['under_35','35_to_50','50_to_75'],default='75_or_more'))
    add('outcomes',np.where(p.w[rows]==0,'active_only',np.where(p.n[rows]==0,'weak_only','both')))
    add('article',b['article'][q[rows]])
    add('multiplicity',np.minimum(3,p.n[rows]))
    add('baseline_order',np.where((base[rows]==idx[:,None]).any(1),'in_10',
          np.where((direct[rows]==cols[:,None]).any(1),'at_11_to_96','outside_96')))
    inputs=signed(BASE/'bFrameA/verified.json',PINS[0])
    xm=load(BASE/'bFrameA/indices.npz',inputs['indices'],['donors','drop','q','eligible'])
    np.testing.assert_array_equal(xm['q'],q);np.testing.assert_array_equal(xm['eligible'],axis)
    drop=xm['drop'][rows,cols]
    donors=xm['donors'][rows][np.arange(25)[None,:]!=drop[:,None]].reshape(len(cols),24)
    assert (donors>=0).all()and(donors<T).all()and(donors!=cols[:,None]).all()
    gram=signed(BASE/'bGramA/verified.json',PINS[1])
    for k in ('seq','esm','domain','cavity','placebo','physical','functional','panel'):
        f=FAST/'bGramA'/(k+'.npy');assert sha(f)==gram['matrices'][k]
        z=np.load(f,allow_pickle=False)
        thirds(k+'_witness',z[cols[:,None],donors].max(1))
        if k=='panel':
            np.fill_diagonal(z,0.)
            breadth=(np.abs(z).sum(1)**2)/(np.square(z).sum(1).clip(1.e-10))
            thirds('panel_breadth',breadth[cols])
    return rows,idx,y,panels,breaks
def run(unit):
    root=BASE/unit;root.mkdir(exist_ok=True,parents=True)
    assert not (root/'verified.json').exists()
    methods,w,q,a,k=orders()
    seal=note(root/'issued.json',dict(plan=sha(PLAN),orders=[SURVEY,PEER],keys=list(methods),interventions=PINS,
             code=sha(__file__),labels=False,assay=ASSAY))
    obs,s,_,_=observations(q,a)
    from carrier_eval20 import interval,LATER
    b=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['sim','family','article','support','groups','fold','distant'])
    p=s.population(obs,np.arange(N),a)
    np.testing.assert_array_equal(b['groups'][q],p.g)
    np.testing.assert_array_equal(b['fold'][q],k)
    np.testing.assert_array_equal(b['sim']<.35,b['distant'])
    row,target,y,panels,breaks=masks(q,a,p,b,methods['direct'],w)
    pos=y>0
    scores={}
    for name,r in methods.items():
        found=r[row]==target[:,None]
        where=found.any(1)
        assert np.all(found.sum(1)<=1)
        credit=(p.y[np.arange(N)[:,None],r]>0).cumsum(1)/np.arange(1,11)
        part=(credit[row]*found).sum(1)*pos/p.n[row].clip(1)
        np.testing.assert_allclose(part.sum(),s.measures(p,r)['ap'].sum(),rtol=0,atol=1.e-9)
        scores[name]=dict(top=where.astype('i4'),first=found[:,0].astype('i4'),credit=part)
    cases=[(v,'direct')for v in ['biology','full','functional','annotation','family','panel','domain','seq','esm','augmented']]
    cases.extend([('full','full.placement'),('full','full_control'),('functional','functional.placement'),
                  ('biology','matched'),('joint_aligned','joint_chem'),('joint_aligned','joint_misplaced'),
                  ('joint_aligned','joint_fixed'),('joint_aligned','full'),('joint_protein','joint_chem')])
    def compare(task):
        method,ref=task
        stats=[];detail=[]
        for series,level,mask in panels:
            for sign,ok in [('active',pos),('weak',~pos)]:
                ix=np.flatnonzero(mask&ok)
                if not len(ix):continue
                group=p.g[row[ix]]
                hit=scores[method]['top'][ix];old=scores[ref]['top'][ix]
                t,inverse=np.unique(target[ix],return_inverse=True)
                inv=inverse.ravel()
                z=hit-old;agg=np.bincount(inv,weights=z)/np.bincount(inv)
                n=len(ix)
                key=dict(method=method,reference=ref,axis=series,level=level,outcome=sign)
                first=scores[method]['first'][ix]-scores[ref]['first'][ix]
                points=scores[method]['credit'][ix]-scores[ref]['credit'][ix]
                g,units=np.unique(group,return_inverse=True)
                amount=np.bincount(units.ravel(),weights=z)
                hide=np.argsort(-np.abs(amount),kind='stable')[:3]
                keep=~np.isin(units.ravel(),hide)
                stats.append(dict(**key,pairs=n,queries=len(np.unique(row[ix])),targets=len(t),hits=int(hit.sum()),
                    before=int(old.sum()),gained=int((z>0).sum()),lost=int((z<0).sum()),difference=int(z.sum()),
                    macro=float(agg.mean()),first=int(first.sum()),map_share=float(points.sum()/14631),
                    drop3=float(z[keep].mean())if keep.any()else 'NA',**interval(z,group)))
                for role in range(4):
                    sel=k[row[ix]]==role
                    detail.append(dict(**key,role=role,pairs=int(sel.sum()),difference=int(z[sel].sum()),
                                      first=int(first[sel].sum()),map_share=float(points[sel].sum()/14631)))
        return stats,detail
    total=[];roles=[]
    with ThreadPoolExecutor(max_workers=min(8,THREADS))as pool:
        for x,z in pool.map(compare,cases):total.extend(x);roles.extend(z)
    tables={k:write(root,k,v)for k,v in dict(slices=total,components=roles,thresholds=breaks).items()}
    h=note(root/'verified.json',dict(code=sha(__file__),issued=seal,tables=tables,plan=sha(PLAN),pairs=len(y),
         comparisons=len(cases),views=len(panels),job=os.environ['PBS_JOBID']))
    log('SEALED',h)
if __name__=='__main__':run(*sys.argv[1:])
