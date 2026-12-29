"""Six held-screen votes with matched graph, spatial and pharmacology contrasts."""
import numpy as np
import json,os,sys,time
from pathlib import Path
from scipy.special import expit
import lightgbm as lgb
from six19 import DESC,load,sha,cut,save
from transport22 import STAMP,axes
from types import SimpleNamespace as Box
PARENT=Path(os.environ['XXII'])
GEO=PARENT/'results/geometry'
BASE=PARENT/'results/choice'
SEEDS=(994850,681224,930351)
PANEL=[
    ('historical',(),None),('topology',('matched',),None),
    ('positions',('single',),None),('shuffled',('permute',),None),
    ('ensemble',('shape',),None),('moments',('moments',),None),
    ('residual',('residual',),None),('mixed',('joint',),None),
    ('no_transfer',('matched','shape','residual','moments'),None),
    ('aligned',('matched','shape','residual','moments'),'protein'),
    ('shuffled_protein',('matched','shape','residual','moments'),'reassigned'),
    ('pocket',('matched','shape','residual','moments'),'site'),
]
VOTES={
    # Fixed recipes. The receiving arms never select training length.
    'choice':dict(weight=.00,depth=4,leaves=10,iterations=160,rate=.036,offset=0.,balance=.85),
    'change':dict(weight=.25,depth=4,leaves=11,iterations=140,rate=.032,offset=1.,balance=.72),
    'switch':dict(weight=.74,depth=5,leaves=17,iterations=180,rate=.032,offset=.68,balance=.8),
}
def stamp():
    return dict(code=sha(Path(__file__)),choices=DESC,targets=STAMP,lgb=lgb.__version__,seeds=list(SEEDS))

def labels(d,arm,p):
    v=cut(d,arm,power=p)
    rows=np.unique(np.r_[v.i,v.a,v.b])
    assert not np.intersect1d(d.scaffold[rows],d.scaffold[v.test]).size
    assert np.all(d.doc[rows]!=arm)
    i,a,b=[np.searchsorted(rows,k)for k in (v.i,v.a,v.b)]
    assert np.all(d.left[rows[a]]==d.left[rows[b]])and np.all(d.right[rows[a]]==d.right[rows[b]])
    return Box(index=rows,sign=d.label[v.i].astype('d'),i=i,a=a,b=b,w=v.w,sw=v.sw,test=v.test)

class Score:
    """Odd held-screen logits. Each measured reversal couples two scores.

    All derivatives come from the training indices in this fold. The Hessian
    is a diagonal upper surrogate from the two-vertex logistic graph.
    """
    def __init__(self,labels,offset,alpha):
        self.v=labels
        self.n=len(labels.index)
        self.offset=np.asarray(offset,dtype='d')
        self.alpha=alpha
    def __call__(self,values,dataset):
        n=self.n
        s=.5*(values[:n]-values[n:])+self.offset
        v=self.v
        a=self.alpha
        prob=expit(-v.sign*s[v.i])
        w=n*(1.-a)*v.w*prob
        grad=np.bincount(v.i,weights=-v.sign*w,minlength=n)
        hess=np.bincount(v.i,weights=w*(1-prob),minlength=n)
        if a>0:
            p=expit(s[v.b]-s[v.a])
            q=.5*n*a*v.sw*p
            l=q*(1-p)
            grad+=np.bincount(v.b,q,minlength=n)-np.bincount(v.a,q,minlength=n)
            hess+=np.bincount(v.b,l,minlength=n)+np.bincount(v.a,l,minlength=n)
        return .5*np.r_[grad,-grad],np.r_[hess,hess].clip(1.e-7)

def base(d):
    signed=[d.margin_ordinary,d.prior,d.pool_contrast_standard_addition,d.margin_General,
            d.margin_base,d.margin_relative_standard,d.margin_contrast_standard,
            d.margin_contrast_pair_active,d.margin_contrast_pair_modulated,d.margin_contrast_pair_coupled]
    fixed=[d.ep,d.kind_gpcr,d.kind_kinase,np.abs(d.prior),np.abs(d.margin_ordinary),np.abs(d.prior-d.margin_ordinary)]
    for h in (d.margin_ordinary,d.prior,d.pool_contrast_standard_addition):
        signed.append(h-d.margin_General)
    return np.column_stack(signed).astype('f'),np.column_stack(fixed).astype('f')

def assemble(d,tag,kinds,transfer):
    m,a=base(d)
    u=[m];v=[a];papers={}
    z,q,l,r=axes(d)
    expected=(q.astype('i8')*2+d.ep.astype('i8'))*len(z['t'])
    for kind in kinds:
        f=GEO/tag/(kind+'.json');c=json.loads(f.read_bytes())
        assert c['channel']==kind and c['inputs']['request']==DESC and c['inputs']['shape']==STAMP
        assert sha(f.with_suffix('.npz'))==c['digest']
        papers[kind]=sha(f)
        with np.load(f.with_suffix('.npz'),allow_pickle=False)as w:
            j=w['which'];loc=w['location']
            np.testing.assert_array_equal(loc[j],np.column_stack([expected+l,expected+r]))
            flags=w['eligible'][q,None].astype('f')
            parts=[]
            if len(kinds)==1:
                parts.extend([w['direct'],w['alternative'][:,[0,1,2,4,5,6,7,10,14,15,16,17,20]],
                              w['positive'][:,[0,3,8,13,18,23]]])
            else:
                parts.extend([w['direct'][:,[0,1,2,4,5,6,7,10,13,14,15,17,20]],
                              w['alternative'][:,[2,5,7,14,20]],w['positive'][:,[0,18]]])
            if transfer is not None:
                parts.append(w[transfer][:,[0,1,2,3,5,7,9,10,13]])
            w0=np.column_stack(parts)
            x=w0[j[:,0]];y=w0[j[:,1]]
            u.append((x-y)*flags);v.append((x+y)[:,::4]*flags)
    pair=np.column_stack(u)
    fixed=np.column_stack(v)
    assert np.isfinite(pair).all() and np.isfinite(fixed).all()
    return pair,fixed,papers

def task(seed,design,fold,model,offset,outpath):
    train=fold.index
    test=fold.test
    n=len(train)
    pairs,fixed=design
    def inputs(ix):
        # Antisymmetry is enforced even with a non-symmetric tree.
        return np.ascontiguousarray(np.column_stack([np.vstack([pairs[ix],-pairs[ix]]),
                                                       np.tile(fixed[ix],(2,1))]),'f')
    base=offset*model['offset']
    loss=Score(fold,base[train],model['weight'])
    data=lgb.Dataset(inputs(train),label=np.zeros(2*n,'f'),free_raw_data=True)
    args=dict(objective=loss,metric='None',feature_pre_filter=False,max_depth=model['depth'],
              num_leaves=model['leaves'],min_data_in_leaf=140,min_sum_hessian_in_leaf=1.,
              lambda_l2=14.,max_bin=47,learning_rate=model['rate'],feature_fraction=.72,
              feature_fraction_seed=seed,seed=seed,verbosity=-1,num_threads=int(os.environ['THREADS']),
              force_col_wise=True,deterministic=True)
    booster=lgb.train(args,data,num_boost_round=model['iterations'])
    x=inputs(test)
    forecasts=[]
    for it in [model['iterations']//2,model['iterations']]:
        z=booster.predict(x,raw_score=True,num_iteration=it,num_threads=args['num_threads'])
        forecasts.append(.5*(z[:len(test)]-z[len(test):])+base[test])
    # Preserve exact portable model, cuts and both half/full snapshots.
    outpath.parent.mkdir(parents=True,exist_ok=True)
    tmp=outpath.with_suffix('.part');booster.save_model(str(tmp))
    tmp.replace(outpath)
    return np.array(forecasts,'f'),sha(outpath),booster.num_trees()

def train(tag,label,start,stop):
    arm=int(os.environ['SLOT'])
    work=BASE/label
    work.mkdir(parents=True,exist_ok=True)
    path=PARENT/'models/choice'/label/str(arm)
    d=load()
    cfg=stamp()
    for name,kinds,transfer in PANEL[int(start):int(stop)]:
        t=time.monotonic()
        f=work/f'{name}.{arm}.npz'
        j=f.with_suffix('.json')
        if j.exists():
            card=json.loads(j.read_bytes())
            assert card['source']==cfg and card['predictions']==sha(f)
            assert all(sha(path/k)==v[0]for k,v in card['models'].items())
            print('CHECKED',name,arm,flush=True)
            continue
        odd,even,up=assemble(d,tag,kinds,transfer)
        outputs={};models={};pop={}
        for vote,model in VOTES.items():
            fold=labels(d,arm,model['balance'])
            pred=[]
            for seed in SEEDS:
                p=path/f'{name}.{vote}.{seed}.txt'
                baseline=d.pool_contrast_standard_addition if vote=='switch'else d.margin_ordinary
                z,h,n=task(seed,(odd,even),fold,model,baseline,p)
                pred.append(z);models[p.name]=[h,n]
                elapsed=round(time.monotonic()-t,2)
                print('FIT',name,arm,vote,seed,n,elapsed,flush=True)
            outputs[vote]=np.asarray(pred)
            pop[vote]=[len(fold.index),len(fold.i),len(fold.a)]
        save(f,index=fold.test,**outputs)
        j.write_text(json.dumps(dict(source=cfg,arm=arm,geometry=up,policy=name,
             features=odd.shape[1]+even.shape[1],training=pop,
             tests=len(fold.test),predictions=sha(f),models=models,seconds=elapsed),indent=1,sort_keys=True))
if __name__=='__main__':train(*sys.argv[1:])
