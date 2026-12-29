"""All-target development comparison. Fit receipts precede any scoring call."""
from pathlib import Path
import sys,time,os,json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from cohort22 import BASE,FAST,T,N,PLAN,THREADS,MODELS,sha,signed,save,load,note,log,HOME
from grid22 import KEYS
from assessment22 import observations,write
PINS=["9cd7954e256758b41bbefacc3be36f112ffea704d1900f5211997bb86d2895f2","84114ca685104b4c93e8e7c6815e7388927960bb39bd08d01730e0bdd9014b28"]
PROOF={0:'direct',1:'protein',2:'scrambled',3:'consensus',4:'panel'}
METRICS=('ap','a1','w1','a10','w10','recall','pref','available96','active25','active50','weak25','reciprocal','rank_pair')
def source(i):
    pilot=i in (0,1,2,5)
    root=BASE/f'bM{i:02d}'
    f=root/'verified.json'
    pin=sha(f)
    d=signed(f,pin)
    assert d['frame']==PINS[0] and d['gram']==PINS[1] and d['name']==KEYS[i] and not d['held_labels']
    assert d['plan']==sha(PLAN)and d['unit']==root.name
    assert d['code']==sha(Path(__file__).with_name('fit22.py' if pilot else 'fit_grid22.py'))
    assert set(d['roles'])==set('0123')
    for k,spec in d['roles'].items():
        assert not spec['held_labels']and spec['role']==int(k)
        assert sha(MODELS/root.name/f'role{k}.txt')==spec['model']
        if i in PROOF:assert spec['verified_replay'] and spec['compared']==PROOF[i]
    return dict(id=i,unit=root.name,name=d['name'],receipt=pin,fit=d['code'],scores=d['scores'],release=d['release'],
        models=[d['roles'][str(k)]['model'] for k in range(4)],replay=i in PROOF)
def compact(b):
    f=BASE/b['unit']/'issued.npz'
    data=load(f,b['scores'])
    q,eligible,y=data['q'],data['eligible'],data['raw']
    assert y.shape==(N,T) and y.dtype==np.float16 and np.isfinite(y).all()
    order=np.empty((N,112),'i2')
    for j in range(0,N,384):
        sl=slice(j,j+384)
        order[sl]=np.argsort(-y[sl].astype('f'),axis=1,kind='stable')[:,:112]
    return b['name'],q,eligible,data['fold'],order
def emit(dest,keys):
    forecasts=[source(k)for k in keys]
    orders={}
    with ThreadPoolExecutor(max_workers=min(6,THREADS))as pool:
        for name,q,axis,fold,ids in pool.map(compact,forecasts):
            if orders:
                for a,b in [(q,reference),(axis,targets),(fold,roles)]:np.testing.assert_array_equal(a,b)
            else:
                reference=q;targets=axis;roles=fold
            orders[name]=ids
    np.testing.assert_array_equal(q,np.delete(np.arange(18324),15874))
    assert len(orders)==len(keys)
    stamp=save(dest/'orders.npz',**orders,q=q,axis=axis,fold=roles)
    receipt=note(dest/'issued.json',dict(plan=sha(PLAN),module=sha(__file__),forecasts=forecasts,
            job=os.environ['PBS_JOBID'],inputs=PINS,rankings=stamp,labels=False,orders=list(orders)))
    return receipt,orders,q,targets,roles,forecasts
def comparisons(keys):
    fixed=[('biology','matched'),('biology','reassigned'),('union','null_union'),('union','biology'),
        ('union','union.nullpanel'),('augmented','augmented.nullbio'),('augmented','augmented.nullpanel'),
        ('augmented','union'),('augmented','full'),('full','biology'),('full','full_control'),
        ('structure','structure_control'),('cavity','placebo'),('structure','whole'),
        ('functional','annotation'),('augmented','augmented.alternate'),('full','full.alternate'),
        ('augmented','panel'),('union','panel'),('full','structure'),('biology','sequence')]
    for k in keys:
        if '.' not in k and k not in ['matched','reassigned','null_union','direct']:fixed.append((k,'direct'))
        if k.endswith('.placement'):fixed.append((k.split('.')[0],k))
    return list(dict.fromkeys((a,b)for a,b in fixed if a in keys and b in keys))
def evaluate(dest,receipt,orders,q,axis,roles,forecasts):
    # Use the historical scorer on the 18,323 later molecules only.
    obs,s,_,control=observations(q,axis)
    from carrier_eval20 import interval,LATER
    p=s.population(obs,np.arange(N),axis)
    np.testing.assert_array_equal(p.fold,roles);np.testing.assert_array_equal(p.q,q)
    data=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['distant','article','groups'])
    distant=data['distant'][q].astype(bool);pub=data['article'][q].astype(bool)
    pos=p.n>0;both=pos&(p.w>0);row=np.arange(N)
    assert (pos.sum(),both.sum())==(14631,6119)
    baseline=s.measures(p,control)
    np.testing.assert_allclose(baseline['ap'][pos].mean(),.6719511444110143,atol=1.e-10,rtol=0)
    signed_y=p.y[:,axis]
    assert np.all((signed_y>0).sum(1)==p.n)and np.all((signed_y<0).sum(1)==p.w)
    aq,at=np.where(signed_y>0);wq,wt=np.where(signed_y<0)
    aa=np.repeat(np.arange(len(aq)),p.w[aq])
    ww=np.concatenate([np.tile(np.arange(begin,begin+count),a)for begin,count,a in
                       zip(p.w.cumsum()-p.w,p.w,p.n)if a and count])
    np.testing.assert_array_equal(aq[aa],wq[ww])
    assert len(aa)==10753
    def measure(b):
        name=b['name']
        idx=orders[name]
        r=axis[idx]
        stats=s.measures(p,r[:,:10])
        hits=signed_y[row[:,None],idx]
        stats['available96']=(hits[:,:96]>0).sum(1)
        stats['active25']=(hits[:,:25]>0).sum(1)
        stats['active50']=(hits[:,:50]>0).sum(1)
        stats['weak25']=(hits[:,:25]<0).sum(1)
        stats['reciprocal']=np.max((hits[:,:10]>0)/np.arange(1,11),axis=1)
        v=load(BASE/b['unit']/'issued.npz',b['scores'],['raw'])['raw']
        left=v[aq,at];right=v[wq,wt]
        outcome=(left[aa]>right[ww]).astype('d')+.5*(left[aa]==right[ww])
        stats['rank_pair']=np.bincount(aq[aa],weights=outcome,minlength=N)/np.maximum(1,p.n*p.w)
        stats['pair']=outcome
        return name,stats
    with ThreadPoolExecutor(max_workers=min(6,THREADS))as pool:
        evidence=dict(pool.map(measure,forecasts))
    evidence['archived_native']=baseline
    masks={'all':np.ones(N,bool),'distant':distant,'familiar':~distant,'publication':pub,
        'multiple':p.n>1,'single':p.n==1,'active_weak':both,'only_weak':(p.w>0)&~pos,
        'no_active_in_direct_96':pos&(evidence['direct']['available96']==0),
        'active_in_96_not_10':pos&(evidence['direct']['available96']>0)&(evidence['direct']['a10']==0),
        **{f'role{k}':p.fold==k for k in range(4)}}
    denom={'ap':pos,'recall':pos,'rank_pair':both,'pref':both,'reciprocal':pos}
    levels=[];effects=[];groups=[]
    for name,z in evidence.items():
        for subset,mask in masks.items():
            ix=mask&pos;si=mask&both
            if not mask.any():continue
            entry=dict(method=name,subset=subset,n=int(mask.sum()),positive=int(ix.sum()),mixed=int(si.sum()),
                       n_active=int(p.n[mask].sum()),n_weak=int(p.w[mask].sum()))
            for k in METRICS:
                x=mask&denom.get(k,masks['all'])
                if k not in z or not x.any():value='NA'
                else:value=float(z[k][x].mean())if k in denom else int(z[k][x].sum())
                entry[k]=value
            levels.append(entry)
    pairs=comparisons(orders)
    def paired(pair):
        name,ref=pair
        a=evidence[name];b=evidence[ref]
        diff=[];fold=[]
        for k in METRICS:
            val=a[k].astype('d')-b[k]
            for subset,mask in masks.items():
                ix=mask&denom.get(k,masks['all'])
                if not ix.any():continue
                x=val[ix];g=p.g[ix]
                data=dict(method=name,reference=ref,metric=k,subset=subset,n=int(ix.sum()),
                       net=float(x.sum()),positive=int((x>1.e-10).sum()),negative=int((x< -1.e-10).sum()))
                if subset.startswith('role'):
                    fold.append(dict(**data,mean=float(x.mean())))
                elif subset=='all'or (k in ('ap','rank_pair','a10','w10','available96')and subset!='publication'):
                    _,inv=np.unique(g,return_inverse=True)
                    effects=np.bincount(inv.ravel(),weights=x)
                    top=np.argsort(-effects,kind='stable')[:3]
                    stay=~np.isin(inv.ravel(),top)
                    diff.append(dict(**data,after_three=float(x[stay].mean())if stay.any()else'NA',
                                    retained=int(stay.sum()),**interval(x,g)))
        return diff,fold
    with ThreadPoolExecutor(max_workers=min(10,THREADS))as pool:
        for a,b in pool.map(paired,pairs):effects.extend(a);groups.extend(b)
    stamp=save(dest/'observed.npz',methods=np.asarray(list(orders)),positive=np.stack([evidence[k]['pair'] for k in orders]),
                pair_q=q[aq[aa]],active=axis[at[aa]],weak=axis[wt[ww]])
    tables={k:write(dest,k,v)for k,v in dict(summary=levels,contrasts=effects,folds=groups).items()}
    card=dict(issued=receipt,code=sha(__file__),job=os.environ['PBS_JOBID'],plan=sha(PLAN),tables=tables,
        pairwise=stamp,arms=len(orders),tests=len(pairs),panel=LATER,independent_open=False)
    proof=note(dest/'verified.json',card)
    for v in sorted((v for v in levels if v['subset']=='all'),key=lambda x:-x['ap'])[:6]:
        log('RANK',v['method'],v['ap'],v['a10'],v['w10'],v['rank_pair'])
    log('SEALED',proof)
def main(unit,selection):
    dest=BASE/unit
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'verified.json').exists()
    ids=list(range(len(KEYS))) if selection=='all'else [int(i)for i in selection.split(',')]
    records=emit(dest,ids)
    log('ISSUED',records[0])
    evaluate(dest,*records)
if __name__=='__main__':main(*sys.argv[1:])
