"""Read sealed disjoint donor permutations, estimate the scatter and mean correction."""
from pathlib import Path
import sys,time,csv
import numpy as np
from threadpoolctl import threadpool_limits
from repeat_source22 import MODES,ARCH,PLAN,b
from report22 import prior
from score20 import coldmetric,METRIC
from pooled22 import scope,compare

def run(tag,permutations,atlas,previous,label):
    start=time.monotonic()
    src=ARCH/permutations/tag
    info=b.get(src/'signed.json')
    assert not info['labels']and info['tag']==tag and info['n']==64
    assert info['plan']==b.sha(PLAN)
    assert info['code']==b.sha(Path(__file__).with_name('repeat_source22.py'))
    assert info['source']==b.sha(ARCH/atlas/tag/'signed.json')
    assert info['forecasts']==b.sha(src/'signs.npz')
    f=b.array(src/'signs.npz')
    prev=ARCH/previous/tag
    before=b.get(prev/'verified.json')
    assert before['atlas']==info['source']
    assert b.sha(prev/'summary.tsv')==before['files']['summary.tsv']
    with (prev/'summary.tsv').open()as stream:
        check={r['method']:r for r in csv.DictReader(stream,delimiter='\t')}
    base,names,main,_,expected=prior(tag)
    dest=ARCH/label/tag
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'verified.json').exists()
    rec={};stamp={};extra={}
    source=np.asarray(f['aligned'],'d')
    for pos,sd in enumerate(b.SEEDS):
        z,y=b.partition(tag,sd,base);v=y[main].astype('d')
        out={main:v}
        sl=source[pos]
        def add(x):return (v[:,None]if x.ndim==2 else v)+1.3*x
        out.update(aligned=add(sl),conditional=add(f['residual'][pos].astype('d')),
                   prior=add(sl-f['prior'][pos]),exposure=add(sl-f['reported'][pos]))
        for mode in MODES:
            moved=f[mode][:,pos].astype('d')
            avg=moved.mean(0)
            out['contrast_'+mode]=add(sl-avg)
            out['offset_'+mode]=add(avg)
            out['inverse_'+mode]=add(-avg)
            out['conditional_'+mode]=add(f['residual'][pos].astype('d')-avg)
            extra[(mode,sd)]=np.hstack([add(sl[:,None]-moved.T),add(moved.T)])
        rec[sd]=z,out
        stamp[str(sd)]=b.digest(np.column_stack(list(out.values())))
    # All transforms fixed before reading recipient outcomes for scoring.
    b.write(dest/'issued.json',dict(code=b.sha(Path(__file__)),source=b.sha(src/'signed.json'),
        plan=b.sha(PLAN),policy=list(out),earlier=b.sha(prev/'verified.json'),scores=stamp,
        random={mode+str(sd):b.digest(x)for (mode,sd),x in extra.items()}))
    keys=list(out)
    ref=[main,'aligned','prior','contrast_all']
    files=b.evaluate(tag,rec,dest,'disjoint_signs',ref,keys)
    with (dest/'summary.tsv').open()as s:
        levels={x['method']:x for x in csv.DictReader(s,delimiter='\t')}
    for field,prevrow in [(main,main),('prior','add_original_contrast'),('aligned','add_original_signed'),
                          ('conditional','add_original_conditional'),('exposure','add_original_exposure')]:
        for m in METRIC:
            delta=abs(float(check[prevrow][m])-float(levels[field][m]))
            assert delta<.000015,(field,prevrow,m,delta)
    comp=[];draws=[]
    for mode in MODES:
        scores=[]
        for sd in b.SEEDS:
            z,_=rec[sd];x=extra[(mode,sd)]
            scores.append(coldmetric.assess(z,x,ids=z['fold']).mean(0))
        mtx=np.mean(scores,axis=0)
        marks=[x for x in info['assessments']if x['mode']==mode]
        for kind,v in zip(['contrast','offset'],np.split(mtx,2)):
            for row,stat in zip(v,marks):
                draws.append(dict(mode=mode,kind=kind,draw=stat['number'],changed=stat['changed'],
                                  **dict(zip(METRIC,row))))
            for j,m in enumerate(METRIC):
                z0=v[:,j]
                delta=z0-float(levels[main][m])
                comp.append(dict(mode=mode,kind=kind,metric=m,mean=z0.mean(),sd=z0.std(ddof=1),
                        p025=np.quantile(z0,.025),p975=np.quantile(z0,.975),dmean=delta.mean(),
                        positive=int((delta>0).sum()),above_signed=int((z0>float(levels['aligned'][m])).sum()),
                        above_first=int((z0>=float(levels['prior'][m])).sum()),draws=len(delta)))
    z,_=rec[b.SEEDS[0]]
    scores={k:np.mean([v[k]for _,v in rec.values()],0)for k in keys}
    est,u,support=scope(z,scores)
    a=[dict(method=k,**dict(zip(METRIC,row)))for k,row in zip(keys,est)]
    c=[]
    for k in ref:
        effect,width=compare(z,est,u,keys.index(k))
        for j,ds,lo in zip(keys,effect,width):
            if j==k:continue
            row=dict(method=j,reference=k)
            for m,v,w in zip(METRIC,ds,lo):row.update({m:v,m+'_lo':v-w,m+'_hi':v+w})
            c.append(row)
    for name,tab in [('draws',draws),('uncertainty',comp),('pooled',a),('pooled_contrasts',c)]:
        f=dest/(name+'.tsv');b.table(f,tab);files[f.name]=b.sha(f)
    b.write(dest/'verified.json',dict(files=files,tag=tag,issued=b.sha(dest/'issued.json'),main=main,
              cohort=len(z['y']),methods=len(keys),whole_support=support,source=b.sha(src/'signed.json'),
              draws=info['n'],atlas=info['source'],seconds=time.monotonic()-start))
    b.log('SIGN RESULT',tag,b.sha(dest/'verified.json'))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
