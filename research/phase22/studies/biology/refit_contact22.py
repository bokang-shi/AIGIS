"""Strict structure-only nominations for the matched peer refit."""
from pathlib import Path
import os,sys,time,gc
import numpy as np
import lightgbm as lgb
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'joint'))
import contact22 as c
from io22 import sha,save,note,signed,load,log,THREADS,HOME
PINS=["6f1076f53ff2feb92e97dd061bf9cdd5c1106be40779260a36666edcfa97d25a","f1e671f70637d52704d36141fc280524e9b65ddc122313d3a022f8a08153853c","61fe331e202664e948c0352d9a02e3c802b23cad11b8ba443251eb20a36da04e","8cee0f8d54ded07dcdaee3bb2198d0b29793e30f7b40085c54d81c0c6f93a48d"]
PLAN=Path(__file__).with_name('PEER.md')
OUT=HOME/'results/attribution'
MODEL=HOME/'models/attribution'
def columns(e,keys):
    edge=e.edges
    first=edge.columns('chemical')
    assert len(first)==len(edge.CHEMICAL)==16 and edge.K==24
    cols=list(first)
    for name in keys:
        assert name in ('protein','consensus','scrambled','relocated')
        for suffix in edge.EVIDENCE:cols.append(edge.FEATURES.index(name+'_'+suffix))
    assert len(set(cols))==16*(1+len(keys))
    return cols
def train(k,unit):
    start=time.monotonic()
    e=c.mount()
    parent=signed(HOME/'results/joint/jContactA'/str(k)/'summary.json',PINS[k])
    assert k==parent['role'] and not parent['test_labels_used']
    record=signed(c.BASE/'results'/c.ORIGINAL/f'{k}_reports.json',c.STAMPS[k])
    src=e.auth.Stage(tuple(record['stage']),e.pairs.SUBDIR)
    x=e.io.Inputs(raw=False)
    root=MODEL/unit/str(k);dest=OUT/unit/str(k)
    for f in [root,dest]:f.mkdir(parents=True,exist_ok=True)
    assert not (dest/'verified.json').exists()
    z,fields,digest=c.train_matrix(e,src,x,k)
    assert digest==parent['pairs'] and e.io.sig(fields['w'])==record['weights']
    assert e.io.sig(fields['y'])==record['loss']
    use=fields['slot']<e.edges.K
    weights=fields['w'][use].copy();weights/=weights.mean()
    # Pair counts for both bands depend only on the number of distinct
    # supplied owners. No model-selected partner is present in this design.
    log('EDGES',k,len(weights),z.shape)
    settings={};models={}
    for tag,keys in [('chem',()),('protein',('protein',)),('reassign',('scrambled',)),
                     ('both',('protein','consensus')),('move',('scrambled','relocated'))]:
        cols=columns(e,keys)
        mat=np.ascontiguousarray(z[use][:,cols])
        for loss in ['y','consistent']:
            name=tag if loss=='y' else tag+'_safe'
            label=fields[loss][use]
            if name=='chem':
                # Already fitted on exactly these columns, weights and edges.
                r=parent['trained']['chem24']
                assert cols==r['columns'] and e.io.sig(label)==r['loss']and r['rows']==len(label)
                file=HOME/'models/joint/jContactA'/str(k)/'chem24.txt'
                assert sha(file)==r['weights']
                cfg=r['settings'];m=lgb.Booster(model_file=str(file))
            else:
                file=root/(name+'.txt')
                m,cfg=e.fit(mat,label,weights,THREADS,e.SEED+k)
                m.save_model(str(file))
            models[name]=m
            settings[name]=dict(loss=loss,rows=len(label),label=e.io.sig(label),columns=cols,
                        weight=sha(file),reference=name=='chem',settings=cfg,seed=e.SEED+k)
            log('TRAINED',name,k,time.monotonic()-start)
        del mat
    del z,fields,weights;gc.collect()
    layouts={}
    for mode in c.LAYOUTS:
        z,pin=e.pairs.restore(src,x,k,k,mode)
        assert pin==parent['held'][mode]['source']
        assert (x.fold[z.q]==k).all() and x.clear[z.q].all()
        kept=z.rank<24
        node={j:getattr(z,j)for j in ('q','owner','bucket')}
        edge={j:getattr(z,j)[kept]for j in ('left','right','rank')}
        u,v=edge['left'],edge['right']
        assert not (z.owner[u]==z.owner[v]).any() and (z.bucket[u]==z.bucket[v]).all()
        m=np.bincount(u,minlength=len(z.q))
        assert m.max()<=24 and m.min()>=1
        t=load(HOME/'results/joint/jContactA'/str(k)/(mode+'.npz'),parent['held'][mode]['packet'])
        for n,y in edge.items():np.testing.assert_array_equal(t[n][kept],y)
        new={}
        for name,model in models.items():
            mat=np.ascontiguousarray(z.traits[kept][:,settings[name]['columns']],'f')
            new[name]=model.predict(mat,num_threads=THREADS).astype('f')
            assert 0<=new[name].min()<=new[name].max()<=1.
        np.testing.assert_array_equal(new['chem'],t['chem24'][kept])
        h=save(dest/(mode+'.npz'),**node,**edge,**new,tanimoto=z.traits[kept,7])
        layouts[mode]=dict(rows=len(m),edges=len(u),min=int(m.min()),max=int(m.max()),packet=h,replay=True)
    stamp=note(dest/'verified.json',dict(role=k,source=PINS[k],plan=sha(PLAN),code=sha(__file__),trainer=sha(c.__file__),
               edges=digest,trained=settings,held=layouts,labels=False,job=os.environ['PBS_JOBID'],seconds=time.monotonic()-start))
    log('CLOSED',k,stamp,time.monotonic()-start)
if __name__=='__main__':train(int(os.environ['SLOT'])-1,sys.argv[1])
