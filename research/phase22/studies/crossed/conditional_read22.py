"""Score pre-issued two-way attention fits on repeated disjoint allocations."""
from pathlib import Path
import os,sys,time,csv
import numpy as np
from threadpoolctl import threadpool_limits
from report22 import b,prior,ROOT,ARCHIVE
PIN='dc61584fa8177e8162c547425f907cf2192237499e4eee9a4e29479dc0030f69'
STAGES=('ep3','ep7','final')
CHANNELS=('score','pair','drug','protein','raw','plain_d','plain_p')

def collect(root,z,sd,cell,arm,rep,epochs):
    i,j=b.cut(z['fold'],cell);b.disjoint(z,i,j)
    f=root/f'{sd}_{cell}_{rep}_{arm}.npz'
    sig=f.with_suffix('.json')
    r=b.get(sig);c=r['cfg']
    assert not r['held_labels'] and c['training']==b.digest(i) and c['held']==b.digest(j)
    assert c['source']==PIN and c['epochs']==epochs and c['labels']==b.digest(z['y'][i])
    assert [c[k]for k in ['allocation','cell','arm','rep']]==[sd,cell,arm,rep]
    assert r['predictions']==b.sha(f)and r['model']==b.sha(f.with_suffix('.pt'))
    u=b.array(f);np.testing.assert_array_equal(u.pop('i'),i);np.testing.assert_array_equal(u.pop('j'),j)
    trace=u.pop('trace')
    assert trace.shape==(epochs,4)and np.isfinite(trace).all()
    for stamp in STAGES:
        parts={k:u[stamp+'_'+k].astype('d')for k in CHANNELS}
        np.testing.assert_allclose(parts['score'],parts['drug']+parts['pair']+parts['protein'],rtol=2.e-5,atol=2.e-5)
    return u,j,dict(receipt=b.sha(sig),model=r['model'],seconds=r['seconds'],forecast=r['predictions'],
                    train_initial=float(trace[0,0]),train_final=float(trace[-1,0]))

def run(tag,series,output,arms,nrep,epochs):
    t=time.monotonic()
    dest=ROOT/'results/crossed'/output/tag
    dest.mkdir(exist_ok=True,parents=True)
    assert not(dest/'verified.json').exists()
    root=ROOT/'models/crossed'/series/tag
    v,names,primary,others,ref=prior(tag)
    note={};records={}
    for sd in b.SEEDS:
        z=b.pack(tag,sd)
        np.testing.assert_array_equal(z['fold'],v['fold'+str(sd)])
        base={key:v[str(sd)][:,names.index(key)].astype('d')for key in (primary,*others)if key in names}
        prev=base[primary]
        for arm in arms:
            whole={}
            for cell in range(16):
                per={}
                for rep in range(nrep):
                    u,j,s=collect(root,z,sd,cell,arm,rep,epochs)
                    note[f'{sd}_{cell}_{rep}_{arm}']=s
                    for name,r in u.items():
                        per[name]=per.get(name,0.)+r.astype('d')/nrep
                for k,r in per.items():
                    a=whole.setdefault(k,np.full(len(z['y']),np.nan))
                    assert np.isnan(a[j]).all()
                    a[j]=r
            assert all(np.isfinite(r).all()for r in whole.values())
            for k in CHANNELS:
                avg=sum(whole[s+'_'+k]*weight for s,weight in zip(STAGES,(.4,.4,.2)))
                if k=='score':base[arm]=avg
                else:base[arm+'_'+k]=avg
            for stamp in STAGES:
                base[arm+'_'+stamp]=whole[stamp+'_score']
        x=base
        use=['aligned','aligned_ep3','aligned_pair','aligned_protein','aligned_drug','aligned_raw']
        x['conditional']=x['aligned_pair']+.5*x['aligned_protein']
        use+=['conditional']
        for comp in arms[1:]:
            key='net_'+comp
            x[key]=x['aligned']-x[comp]
            use.extend([comp,key])
            x['pair_net_'+comp]=x['aligned_pair']-x[comp+'_pair']
        if 'pointwise'in x:
            x['voted']=.5*x['aligned']+.5*x['pointwise']
            x['special']=x['aligned_pair']+.35*x['pointwise_drug']+.65*x['pointwise_protein']
            use.extend(['voted','special'])
        for key in use:
            for w in [.025,.09,.30]:
                x['inc_'+key+'_'+format(w,'.3g')]=prev+w*x[key]
        records[sd]=(z,x)
    path=dest/'issued.json'
    b.write(path,dict(tag=tag,code=b.sha(Path(__file__)),training_source=PIN,prior=ARCHIVE[tag][1],
                      arms=arms,replicates=nrep,cells=note,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    methods=list(records[b.SEEDS[0]][1])
    with threadpool_limits(1,user_api='blas'):
        files=b.evaluate(tag,records,dest,'conditional22',[primary,*arms],methods)
    with (dest/'summary.tsv').open()as f: rows=list(csv.DictReader(f,delimiter='\t'))
    v=next(r for r in rows if r['method']==primary)
    assert abs(float(v['auroc'])-ref)<1.e-6
    for k in ('auroc','ap','within_drug','within_protein'):
        s=max(rows,key=lambda r:float(r[k]))
        b.log(tag,k,s['method'],s[k],v[k])
    b.write(dest/'verified.json',dict(files=files,tag=tag,source=series,prior=ARCHIVE[tag][1],prior_method=primary,
                 issued=b.sha(path),methods=len(methods),count=len(note),seconds=time.monotonic()-t))
    b.log('PASS',b.sha(dest/'verified.json'))
if __name__=='__main__':
    tag,series,output,arms,nrep,epochs=sys.argv[1:]
    run(tag,series,output,arms.split(','),int(nrep),int(epochs))
