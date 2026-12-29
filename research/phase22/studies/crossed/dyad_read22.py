"""Independent reconstruction and source-only scoring for crossed motif fits."""
from pathlib import Path
import os,sys,csv,time,json
import numpy as np
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import score20 as s
from report22 import prior,b
from pooled22 import scope,compare
HOME=Path(os.environ['XXII'])
SHARED=HOME/'results/crossed'
BANK=HOME/'models/crossed'
PINS={'bindingdb':'5c33700113d7db2837b7c336479b6b4d0915f2518c4defa102ee5a3193f62239',
      'biosnap':'01d97ab979bb81128f57aebaf247af9c55256c50db5cba1e75e7fe419f3174f2'}
def cell_data(tag,series,sd,cell,z,recipes,reps):
    i,j=b.cut(z['fold'],cell)
    b.disjoint(z,i,j)
    bank=BANK/series/tag
    config={}
    weight=[]
    preds={}
    for name in recipes:
        matrices=[]
        for rep in reps:
            p=bank/f'{sd}_{cell:02d}_{name}_{rep}.npz'
            r=p.with_suffix('.json')
            packet=b.get(r)
            cfg=packet['cfg']
            assert cfg['source']==b.sha(Path(__file__).with_name('dyad22.py'))
            assert not packet['read_forecast_labels'] and cfg['series']==sd and cfg['cell']==cell
            assert cfg['recipe']==name and cfg['repeat']==rep and cfg['data']==PINS[tag]
            assert cfg['training']==b.digest(i) and cfg['forecast']==b.digest(j)
            assert cfg['labels']==b.digest(z['y'][i]) and packet['payload']==b.sha(p)
            config[r.name]=b.sha(r)
            fields=['baseline']+[f'{a}_{c}'for a in ('aligned','rotated')for c in ('plain','paired')]
            a=b.array(p,['i','j']+fields)
            np.testing.assert_array_equal(a['i'],i);np.testing.assert_array_equal(a['j'],j)
            mats=np.column_stack([a[k] for k in fields])
            assert mats.shape==(len(j),17)and np.isfinite(mats).all()
            for start in (1,5,9,13):
                residual=mats[:,start+3]-mats[:,start:start+3].sum(1)
                assert np.ptp(residual)<2e-5
            matrices.append(mats)
        x=np.mean(matrices,axis=0,dtype=np.float64)
        preds[name+'_plain']=x[:,4]
        preds[name+'_paired']=x[:,8]
        preds[name+'_specific']=.5*(x[:,3]+x[:,7]-x[:,11]-x[:,15])
        weight.append(x)
    overall=np.mean(weight,0)
    preds['molecule']=overall[:,0]
    for m,offset in [('aligned',1),('rotated',9)]:
        first,second=overall[:,offset:offset+4],overall[:,offset+4:offset+8]
        preds[m+'_plain']=first[:,3]
        preds[m+'_ranking']=second[:,3]
        combined=.48*first+.52*second
        for k,n in enumerate(['drug','protein','cross','score']):
            preds[m+'_'+n]=combined[:,k]
        preds[m+'_with_protein']=combined[:,1]+combined[:,2]
    preds['increment']=preds['aligned_score']-preds['molecule']
    preds['assignment']=preds['aligned_score']-preds['rotated_score']
    preds['interaction']=preds['aligned_cross']-preds['rotated_cross']
    preds['dual']=preds['aligned_with_protein']-preds['rotated_with_protein']
    return j,preds,config
def merge(tag,series,recipes,reps):
    previous,names,main,ctrl,expected=prior(tag)
    records={};data={}
    for sd in b.SEEDS:
        z,archive=b.partition(tag,sd,previous)
        base=archive[main]
        features={}
        with ThreadPoolExecutor(max_workers=min(8,b.THREADS)) as pool:
            sets=pool.map(lambda cell:cell_data(tag,series,sd,cell,z,recipes,reps),range(16))
            for j,views,cards in sets:
                records.update(cards)
                for name,x in views.items():
                    v=features.setdefault(name,np.full(len(z['y']),np.nan))
                    assert np.isnan(v[j]).all()
                    v[j]=x
        assert all(np.isfinite(x).all()for x in features.values())
        scores={main:base,**features}
        for k in ['molecule','aligned_score','rotated_score','aligned_with_protein',
                  'aligned_protein','aligned_cross','aligned_drug','aligned_ranking','aligned_plain',
                  'interaction','assignment','dual','increment']:
            for w in [.025,.085,.26]:
                scores['correction_'+k+'_'+format(w,'.4g')]=base+w*features[k]
        for k in recipes:scores['correction_'+k]=base+.08*features[k+'_paired']
        data[sd]=z,scores
    return data,records,main,expected
def run(tag,series,out,config,seeds):
    start=time.monotonic()
    dst=SHARED/out/tag
    dst.mkdir(exist_ok=True,parents=True)
    recipes=config.split(',');reps=list(map(int,seeds.split(',')))
    data,pins,main,expected=merge(tag,series,recipes,reps)
    assert len(pins)==len(reps)*len(recipes)*96
    signature={str(sd):b.digest(np.column_stack(list(x.values())))for sd,(z,x)in data.items()}
    z,scores=data[b.SEEDS[0]]
    keys=list(scores);assert keys[0]==main
    p=dst/'issued.json'
    b.write(p,dict(tag=tag,main=main,code=b.sha(Path(__file__)),fit=b.sha(Path(__file__).with_name('dyad22.py')),
        recipes=recipes,reps=reps,scores=signature,methods=keys,pins=pins))
    refs=[main,'molecule','rotated_score','aligned_plain','correction_rotated_score_0.085']
    files=b.evaluate(tag,data,dst,'motif',refs,keys)
    with (dst/'summary.tsv').open()as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    assert abs(float(rows[0]['auroc'])-expected)<1.e-6
    for k in s.METRIC:
        winner=max(rows,key=lambda a:float(a[k]))
        b.log(tag,k,winner['method'],winner[k],rows[0][k])
    # Pool whole development forecasts using natural scores only. No
    # cross-rectangle correction offsets are estimated from the new rows.
    means={k:np.mean([x[k]for _,x in data.values()],axis=0,dtype='d')for k in keys}
    pooled,fluence,support=scope(z,means)
    average=np.zeros_like(pooled);error=np.zeros_like(fluence)
    for sd,(view,values)in data.items():
        for k in ('drug','t','y','dc','tc'):np.testing.assert_array_equal(z[k],view[k])
        assert list(values)==keys
        a,u,people=scope(view,values)
        assert people==support
        average+=a/len(data);error+=u/len(data)
    level=[];effect=[]
    for method,point,uncertainty in [('average_score',pooled,fluence),('average_metrics',average,error)]:
        for k,v in zip(keys,point):level.append(dict(summary=method,method=k,**dict(zip(s.METRIC,v))))
        for ref in refs:
            diff,half=compare(z,point,uncertainty,keys.index(ref))
            for k,row,tol in zip(keys,diff,half):
                if k==ref:continue
                d=dict(summary=method,method=k,reference=ref)
                for metric,value,width in zip(s.METRIC,row,tol):
                    d[metric]=value;d[metric+'_lo']=value-width;d[metric+'_hi']=value+width
                effect.append(d)
    for name,tbl in [('pooled',level),('pooled_contrasts',effect)]:
        f=dst/(name+'.tsv')
        b.table(f,tbl);files[f.name]=b.sha(f)
    b.write(dst/'verified.json',dict(files=files,tag=tag,issued=b.sha(p),training_parts=len(pins),main=main,
       cohort=len(z['y']),methods=len(keys),whole_support=support,seconds=round(time.monotonic()-start,2)))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
