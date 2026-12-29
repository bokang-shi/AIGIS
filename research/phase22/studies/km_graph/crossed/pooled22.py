"""Separate whole-table cross-fitted scores from within-rectangle averages.

Every constituent score removes both clusters of the row it predicts.
No calibration, probabilities, quantiles or moments computed on test outcomes.
"""
import os,sys,json,hashlib
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
import score20 as s
from report22 import b,prior,ROOT

SOURCES={
'bindingdb':{'attnA':'05ae7641b13144281a50ef09b7cdc8fa3b3495ff0c17856a605901c7614a04e1',
'densityA':'005c16d990770c576ab8c88c2985a541e3bb24e686be2bde1972666fee1005f6',
'remA':'971cc7584f1267180ac9c9f0ba986caabdfad7ca9f8ea4d1d7cbd4bb017b9c9c'},
'biosnap':{'attnA':'ea4a52e404061de8ac57766db08a378e72f08cfec48d9f3e233ff0521e33beec',
'densityA':'3d6bd283e0dad9640fa73d1b7ea09e91c76a40493379124050b2cf2ce1106f9b',
'remA':'3d014f4f74cf31fdb6459dcaeeb8e967bd75854ecb52a44ee5a48a7a0bf927cb'}}
def assemble(tag,record):
    v,fields,primary,controls,expected=prior(tag)
    banks={}
    for name,pin in SOURCES[tag].items():
        stem=ROOT/'results/crossed'/name/tag
        assert b.sha(stem/'verified.json')==pin
        card=b.get(stem/'verified.json')
        assert b.sha(stem/'forecasts.npz')==card['files']['forecasts.npz']
        banks[name]=b.array(stem/'forecasts.npz')
    data={}
    for sd in b.SEEDS:
        z,baseline=b.partition(tag,sd,v)
        if data:
            for k in ['y','drug','t','dc','tc']:np.testing.assert_array_equal(z[k],data[b.SEEDS[0]][0][k])
        def collection(a):
            ref=banks[a]
            u=ref[str(sd)]
            np.testing.assert_array_equal(ref['fold'+str(sd)],z['fold'])
            x=dict(zip(ref['names'].tolist(),u.T,strict=True))
            np.testing.assert_allclose(x[primary],baseline[primary],rtol=0.,atol=2.e-6)
            return x
        ct,den,reg=[collection(a)for a in ('attnA','densityA','remA')]
        base=baseline[primary]
        scores={k:baseline[k]for k in (primary,*controls)}
        value={'attn':ct['aligned'],'swapped':ct['reassigned'],'regression':reg['aligned'],
            'chemistry':reg['chemistry'],'empirical':den['aligned'],'chemical_neighbours':den['molecule']}
        scores.update(value)
        if tag=='bindingdb':
            scores['small_placebo']=ct['inc_reassigned_0.025']
            scores['bias_control']=ct['inc_net_reassigned_0.09']
        # Fixed logit differences remove the chemical-only or reassigned signal.
        # No normalisation on the evaluation side, even across allocations.
        correction={'graph':ct['conditional'],'targets':ct['aligned_protein'],
             'contact':ct['aligned_pair'],'contrast':ct['aligned']-ct['reassigned'],
             'reg_targets':reg['aligned_learned_target'],'reg_contrast':reg['projection'],
             'reg_pair':reg['interaction'],'density_pair':den['interaction']}
        for k,w in [('graph',.30),('targets',.1),('contact',.2),('contrast',.09),
               ('reg_targets',.45),('reg_contrast',1.0125),('reg_pair',.18),('density_pair',.27)]:
            scores['add_'+k]=base+correction[k]*w
        scores['cooperative']=base+.5*(scores['add_graph']+scores['add_reg_contrast']-2.*base)
        scores['interaction']=base+.5*(scores['add_contact']+scores['add_reg_pair']-2.*base)
        scores['counterfactual']=base+.5*(scores['add_contrast']+scores['add_reg_contrast']-2.*base)
        assert all(np.isfinite(x).all()for x in scores.values())
        data[sd]=z,scores
    record['panel']=tag;record['baseline']=primary;record['expected']=expected
    return data

def scope(z,scores):
    y=z['y']
    x=np.column_stack(list(scores.values())).astype('d')
    point=s.coldmetric.stats(y,x,z['drug'],z['t'])
    for j in [0,len(scores)-1]:
        np.testing.assert_allclose(point[j,:2],[roc_auc_score(y,x[:,j]),average_precision_score(y,x[:,j])],atol=2.e-10)
    inf=s.cluster19.influence(y,x)
    flux=[inf];support={}
    for k,u,v in [('drug','dc','tc'),('t','tc','dc')]:
        e,g,l,(n,p)=s.axis(y,x,z[k],z[u],z[v])
        idx=2 if k=='drug'else 4
        np.testing.assert_allclose(point[:,idx:idx+2],e,atol=2.e-10)
        flux.extend([g,l]);support[k]=(int(n),int(p))
    return point,np.concatenate(flux,2),support
def compare(z,pt,f,i):
    d=f-f[:,i:i+1]
    half=[s.effect(z,d[:,:,:2])]
    for h,(u,v)in enumerate([('dc','tc'),('tc','dc')]):
        x,y=2+4*h,4+4*h
        half.append(1.96*np.sqrt(s.cluster19.scatter(z[u],d[:,:,x:y])+s.cluster19.scatter(z[v],d[:,:,y:y+2])))
    return pt-pt[i],np.column_stack(half)

def run(tag,label):
    dest=ROOT/'results/crossed'/label/tag
    dest.mkdir(exist_ok=True,parents=True)
    docs=dict(inputs=SOURCES[tag],script=b.sha(Path(__file__)),seeds=b.SEEDS)
    data=assemble(tag,docs)
    z,scores=data[b.SEEDS[0]]
    names=list(scores)
    base=docs['baseline']
    assert names[0]==base
    # Lock weights and every assembled score before calling metric code.
    issue={str(sd):b.digest(np.column_stack(list(x.values())))for sd,(_,x)in data.items()}
    stamp=dest/'issued.json'
    b.write(stamp,dict(**docs,names=names,forecasts=issue))
    history=b.evaluate(tag,data,dest,'replayed',[base,'attn'],[])
    aggregate=[];flux=[];rows=[]
    means={k:np.mean([x[k]for _,x in data.values()],axis=0,dtype=np.float64)for k in names}
    for sd,(source,values) in data.items():
        assert names==list(values)
        point,error,support=scope(source,values)
        aggregate.append(point);flux.append(error)
        for k,t in zip(names,point):rows.append(dict(seed=sd,method=k,**dict(zip(s.METRIC,t))))
    pooled,influence,info=scope(z,means)
    stats=[('average_metrics',np.mean(aggregate,0),np.mean(flux,0)),('average_score',pooled,influence)]
    refs=[base,'swapped','chemical_neighbours','chemistry']
    total=[];compare_rows=[]
    for mode,values,f in stats:
        for k,t in zip(names,values):
            total.append(dict(summary=mode,method=k,n=len(z['y']),positive=int(z['y'].sum()),**dict(zip(s.METRIC,t))))
        for ref in refs:
            effect,half=compare(z,values,f,names.index(ref))
            for j,k in enumerate(names):
                if k==ref:continue
                row=dict(summary=mode,method=k,reference=ref)
                for key,d,w in zip(s.METRIC,effect[j],half[j]):
                    row[key]=d;row[key+'_lo']=d-w;row[key+'_hi']=d+w
                compare_rows.append(row)
    import csv
    with (dest/'summary.tsv').open()as handle:
        original=next(v for v in csv.DictReader(handle,delimiter='\t') if v['method']==base)
    assert abs(float(original['auroc'])-docs['expected'])<1.e-6
    for key,entries in [('pooled',total),('pooled_contrasts',compare_rows),('by_allocation',rows)]:
        path=dest/(key+'.tsv');b.table(path,entries);history[path.name]=b.sha(path)
    for mode,values,_ in stats:b.log(tag,mode,base,values[0].round(6),names[np.argmax(values[:,0])],values[:,0].max())
    b.write(dest/'verified.json',dict(**docs,files=history,issued=b.sha(stamp),whole_support=info))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):
        for tag in ['bindingdb','biosnap']:run(tag,sys.argv[1])
