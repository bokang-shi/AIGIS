"""Historical H1 development evaluation, after every molecular library was forecast."""
import os,sys,csv,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
import numpy as np
from graph22 import OUT,ROOT,SCR,N,HEADER,THREADS,L,UPLOAD,sha,write,prepare
from vote22 import METHODS
GRAPH='996349349d82f2b00a155f7ba25dfce5c7b91cac2af16321e2f6054b5fe97714'
READER='22db64e5414503a59aab7aab9b432ff9fca63921dacd5ef6fe997e28c4173b83'
ENGINE='b269a7bb04c69e45e13a222dfa18d747eb8be34c1617f23b4546e407b7e60a3a'
EVAL='eba047dba98e7e9264ab3095931971a15261fff64ba08aeeb204ed83f0358e2c'
T=2637
def table(p,rows):
    with p.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
    return sha(p)
def registry(tag,predictors):
    files={};seals={}
    for name in predictors:
        path=OUT/tag/(name+'.json')
        h=json.loads(path.read_bytes())
        assert h['graph']==GRAPH and h['base']==name and h['policies']==METHODS and h['layouts']==L
        assert h['valid']>=100 and not h['labels']
        assert h['code']==READER and h['cpp']==ENGINE and h['input']==UPLOAD
        a=SCR/tag/(name+'.npy')
        assert sha(a)==h['issued']
        files[name]=a;seals[name]=sha(path)
    return files,seals
def evaluation():
    receipt=ROOT/'receipts'/('joint22readA-'+EVAL[:16]+'.json')
    assert sha(receipt)==EVAL
    r=json.loads(receipt.read_bytes())
    for k,v in r.items():assert sha(ROOT/k)==v['sha256']
    f=ROOT/'evaluation/h1A/grading.npz'
    assert sha(f)=='ee162edbcdc21fa7d103a386debf40828101045f24fd7b63c6d1f999470ff2d9'
    with np.load(f)as z:b=NS(**{k:z[k]for k in z.files})
    b.count=np.bincount(b.truth//T,minlength=N)
    assert (b.count>0).sum()==80526 and len(b.truth)==109324
    b.ground=np.zeros(N*T,bool);b.ground[b.truth]=True
    b.r=(np.arange(N,dtype='i8')*T)[:,None]
    b.pos=b.count>0
    b.sc=np.unique(b.scaffold[b.pos],return_inverse=True)[1].ravel()
    order=np.argsort(b.panel,kind='stable')
    cuts=np.r_[0,np.cumsum(np.bincount(b.panel))]
    pairs=[];groups=[];docs=[];ep=[]
    for i in np.unique(b.panel):
        k=order[cuts[i]:cuts[i+1]]
        a=k[b.outcome[k]==1];v=k[b.outcome[k]==0]
        if len(a)*len(v)==0:continue
        p,q=np.repeat(a,len(v)),np.tile(v,len(a))
        groups.extend([len(docs)]*len(p));pairs.append(np.stack([p,q]))
        docs.append(b.doc[k[0]]);ep.append(b.endpoint[k[0]])
    b.p,b.d=np.concatenate(pairs,1)
    b.g=np.asarray(groups);b.ng=np.bincount(b.g)
    b.kd=np.asarray(ep)=='Kd';b.papers=np.asarray(docs)
    assert b.kd.sum()==29 and b.ng[b.kd].sum()==14657
    b.ka=(b.endpoint=='Kd')&(b.outcome==1)
    b.kw=(b.endpoint=='Kd')&(b.outcome==0)
    return b

def measure(x,b):
    act=b.ground[b.r+x]
    s=x[b.q]==b.t[:,None]
    score=s.any(1)*(10-s.argmax(1))
    agree=.5+.5*np.sign(score[b.p]-score[b.d])
    probability=np.bincount(b.g,weights=agree)/b.ng
    ap=((act.cumsum(1)*act)/np.arange(1.,11.)).sum(1)/np.maximum(1,b.count)
    weak=(score>0)&(b.outcome==0)
    n=act.sum(1)
    return NS(ap=ap,first=act[:,0],count=n,weak=weak,pref=probability,
              totals=dict(map10=ap[b.pos].mean(),hit1=act[b.pos,0].mean(),hit10=act[b.pos].any(1).mean(),
                     recall=(n[b.pos]/b.count[b.pos]).mean(),active1=int(act[:,0].sum()),active10=int(n.sum()),
                     signed_active=int(((score>0)&(b.outcome==1)).sum()),weak=int(weak.sum()),
                     active_kd=int((score[b.ka]>0).sum()),weak_kd=int(weak[b.kw].sum()),
                     panel_kd=probability[b.kd].mean(),preference=probability.mean()))
def paired(v,group):
    c=np.bincount(group)
    m=np.bincount(group,weights=v)
    mu=v.mean();k=len(c)
    se=np.sqrt((np.square(m-mu*c).sum()*k/(k-1)))/len(v)
    return dict(delta=mu,lo=mu-1.96*se,hi=mu+1.96*se,scaffolds=k,remove_one=np.min((m.sum()-m)/(len(v)-c)),up=int((m>1.e-8).sum()),down=int((m< -1.e-8).sum()))
def delta(v,u,b):
    x=(v.ap-u.ap)[b.pos]
    return dict(**paired(x,b.sc),first_delta=v.totals['active1']-u.totals['active1'],
             recovered=v.totals['active10']-u.totals['active10'],
             weak_delta=v.totals['weak']-u.totals['weak'],
             signed_delta=v.totals['signed_active']-u.totals['signed_active'],
             preference_delta=v.totals['preference']-u.totals['preference'])

def run(tag,label):
    start=time.monotonic()
    z=prepare()
    predictors=z['names'].tolist()
    files,seals=registry(tag,predictors)
    dest=OUT/label
    dest.mkdir(exist_ok=True,parents=True)
    b=evaluation()
    clean=b.pos&z['clean']
    assert clean.sum()==80466,int(clean.sum())
    def review(name):
        ais=[];comparisons=[];signs=[]
        src=z['orders'][:,predictors.index(name)]
        original=measure(src,b)
        if name=='hybrid_certain_selective':
            assert abs(original.totals['map10']-.6677339640902835)<1e-9,original.totals
            assert original.totals['active_kd']==622 and original.totals['weak_kd']==30
        if name=='risk14':assert abs(original.totals['map10']-.6630514255334605)<1.e-9
        f=np.load(files[name],mmap_mode='r')
        assert f.shape==(N,len(L),len(METHODS),10)
        def record(layout,policy,val):
            ais.append(dict(base=name,layout=layout,policy=policy,**val.totals,map_clean=val.ap[clean].mean()))
            for group,ids in [('Kd',b.kd),('other',~b.kd)]:
                p=val.pref[ids]-original.pref[ids]
                signs.append(dict(base=name,layout=layout,policy=policy,subset=group,panels=len(p),
                  preference=val.pref[ids].mean(),changed=int((np.abs(p)>1.e-10).sum()),delta=p.mean(),
                  remove_one=float(np.min((p.sum()-p)/(len(p)-1)))))
        record('single','single',original)
        for j,layout in enumerate(L):
            values=[measure(np.ascontiguousarray(f[:,j,k]),b)for k in range(len(METHODS))]
            for k,(value,policy)in enumerate(zip(values,METHODS)):
                record(layout,policy,value)
                for key,other in [('single',original),('similarity12',values[1])]:
                    if key==policy:continue
                    comparisons.append(dict(base=name,layout=layout,policy=policy,reference=key,**delta(value,other,b)))
        top=max(ais,key=lambda a:a['map10'])
        print('REVIEW',name,top['policy'],top['layout'],top['map10'],flush=True)
        return ais,comparisons,signs
    with ThreadPoolExecutor(max_workers=min(THREADS,len(predictors)))as pool:
        batches=list(pool.map(review,predictors))
    rep={};totals={}
    for i,s in enumerate(['overall','paired','signed']):
        rows=[r for t in batches for r in t[i]]
        rep[s]=table(dest/(s+'.tsv'),rows);totals[s]=len(rows)
    assert totals['overall']==710
    summary=dict(job=os.environ['PBS_JOBID'],evaluated=EVAL,receipts=seals,code=sha(Path(__file__)),
        tables=rep,counts=totals,nclean=int(clean.sum()),npositive=int(b.pos.sum()),
        panels=len(b.ng),elapsed=round(time.monotonic()-start,1))
    write(dest/'verified.json',summary)
    print('COMPLETE',label,sha(dest/'verified.json'),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
