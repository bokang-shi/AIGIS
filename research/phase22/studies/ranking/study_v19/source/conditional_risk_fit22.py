"""Train role-contained OOF calibration on the archived v14 orders only.

Each estimator sees a strict subset of one role. Whole groups, including
all shared ligand owners, are assigned to an omitted fifth. All four roles
reuse the same earlier-trained response networks, with a separate
calibration of the independent or joint orders. A query's role identifies
training permissions only. Scores have no access to identity or group.
"""
from vault import *
from portable.conditional_risk22 import channels,issue,KEYS
from scipy.special import expit
import argparse
D=OUT/'retrospective'
BASE=D/'conditioned'
DEST=BASE/'adapt'
INPUT='d303099cf8bd10b7f17cad2c4336629574b62ab5723b293dfb5a9ec32fd2bda9'
MODELS=('common','conditional','paired')
LOCK='c9b858df6b1a98f089b9db251f884f3036803347b5f3ea54c3537870ee72f71b'
EXTRA=('contrast_aligned','contrast_permuted','contrast_omitted')
OWN=('41d1a58de21eb808d8840566d83e77573deeefd0a7224ca2df4d2ea7d4fe4e8a',
     '4360addb0fe56f9196f6dc44e4e4eec7ffa84a51efda3d449646139517942940',
     '8bd8ad0abcc4a8026d7849672e8ed50b20c1a2b804b1ca21940ef780d882ad08',
     'a0e7b3fa0a6de4bd311ad3e0762416e547237a702e6d07337035141219745f74')
STUDIES={'prior':MODELS,'active':MODELS+EXTRA[:1],'all':MODELS+EXTRA,
         'control':MODELS+EXTRA[1:2],'blank':MODELS+EXTRA[2:]}
def context():
    origin=D/'menus/orders_v14.json';card=file(check(origin,INPUT));assert not card['labels']
    a=read(check(origin.with_suffix('.npz'),card['packet']),'q','target','axis','fold')
    assert card['roles']==['ind','joint']
    for k,v in a.items():assert sig(v)==card['fields'][k]
    q=a['q'];v=roster();eq(q,np.flatnonzero(v['safe']));eq(v['fold'][q],a['fold'])
    eq(a['axis'],v['eligible']);checkorder(a['target'].reshape(-1,10),a['axis'])
    # Order assignment uses no assay labels and no molecular scores.
    covered=np.zeros(len(q),bool);sub=np.full(len(q),-1,'i2');owner=np.full(len(q),-1,'i4')
    groups=v['groups'][q]
    for k,h in enumerate(OWN):
        p=MID/f'joint/ballot/edges{k}.npz'
        z=read(check(p,h),'owners','q','eligible');mask=z['eligible']
        j=np.searchsorted(q,z['q'][mask]);eq(q[j],z['q'][mask]);eq(a['fold'][j],np.full(len(j),k))
        assert not covered[j].any()
        owner[j]=z['owners'][mask];covered[j]=True
        eligible=np.flatnonzero(a['fold']==k)
        eq(np.sort(j),eligible)
        assert len(np.unique(owner[j]))==len(np.unique(np.column_stack([groups[j],owner[j]]),axis=0))
        gid,ix,count=np.unique(groups[j],return_inverse=True,return_counts=True)
        rng=np.random.default_rng(57290+k)
        route=np.empty(len(count),int);bins=np.zeros(5,int)
        for r in np.lexsort((rng.random(len(count)),-count)):
            b=bins.argmin();route[r]=b;bins[b]+=count[r]
        sub[j]=route[ix.ravel()]
    assert covered.all()and (sub>=0).all()and len(np.unique(groups))==1322
    return a,sub,owner,groups
def heads(models):
    donors={};parts=[]
    file(check(BASE/'forecast_lock.json',LOCK))
    for name in models:
        p=BASE/(name+'.json');r=file(p)
        assert r['input']==INPUT and r['measured']==False
        check(HERE/'conditioned_orders22.py',r['apparatus'])
        x=read(check(p.with_suffix('.npz'),r['stored']),'records')['records']
        assert sig(x)==r['values']and x.shape==(18323,2,10,8)
        donors[name]=sha(p);parts.append(x)
    return donors,np.stack(parts,axis=3)
def training(ids,candidates,group):
    # Gather only the rows authorized for this fit.
    v=read(check(EARLY/'bank_later.npz',OBS),'pos','neg','groups')
    eq(v['groups'][ids],group)
    keys=ids[:,None].astype('i8')*P+candidates
    def signed(kind):
        z=v[kind].ravel();return z[np.isin(z//P,ids)]
    p,n=signed('pos'),signed('neg')
    pos=np.isin(keys,p);weak=np.isin(keys,n)
    assert not (pos&weak).any()
    total=np.bincount(p//P,minlength=N)[ids]
    targets=np.stack([pos/np.maximum(1,total[:,None]),weak,pos],axis=-1)
    g,i,c=np.unique(group,return_inverse=True,return_counts=True)
    mass=c[i.ravel()]**(-.23);mass/=mass.mean()
    return targets,np.repeat(mass,10)
def fit(x,y,w):
    x=x.astype('f8').reshape(-1,x.shape[-1])
    y=y.reshape(-1,len(KEYS));stats=np.stack((x.mean(0),np.maximum(x.std(0),.01)))
    v=np.ascontiguousarray(np.c_[np.ones(len(x)),np.clip((x-stats[0])/stats[1],-8,8)])
    co=np.zeros((v.shape[-1],len(KEYS)),'f8')
    prior=np.average(y,axis=0,weights=w)
    co[0]=np.log(prior/(1-prior))
    penalty=np.full(v.shape[1],260.);penalty[0]=0.;penalty[1:7]=13.
    for j in range(len(KEYS)):
        b=co[:,j]
        for step in range(26):
            z=v@b;p=expit(z);a=w*p*(1.-p)
            g=(v.T@(w*(p-y[:,j])))+b*penalty
            if np.max(np.abs(g))<.00004:break
            h=v.T@(v*a[:,None])+np.diag(penalty)
            db=np.linalg.solve(h,g)
            # Protect the first iteration against overshoot on sparse signs.
            b-=db/max(1.,np.max(np.abs(v@db))/5.)
        if np.max(np.abs(g))>.0002:raise ValueError((j,step,np.max(np.abs(g))))
    return stats,co
def run(name):
    guard();out=DEST/name
    assert not (out/'actions.json').exists()
    original,sub,own,g=context();source,matrix=heads(STUDIES[name])
    q=original['q'];roles=original['fold'];target=original['target']
    weights={};ledger=[];actions={k:np.full(target.shape,np.nan,'f')for k in KEYS}
    for mode in range(2):
        for role in range(4):
            idx=np.flatnonzero(roles==role)
            x=channels(matrix[idx,mode]);used=np.zeros(len(idx),bool)
            for fold in range(5):
                test=sub[idx]==fold;train=~test;a,b=idx[train],idx[test];used|=test
                for field in [q,g,own]:assert not np.intersect1d(field[a],field[b]).size
                y,w=training(q[a],target[a,mode],g[a])
                stats,coef=fit(x[train],y,w)
                key=f'm{mode}r{role}s{fold}'
                weights[key+'_stats']=stats;weights[key+'_weights']=coef
                pred=issue(x[test],stats,coef)
                for k,z in pred.items():actions[k][b,mode]=z
                ledger.append(dict(key=key,fit=sig(q[a]),held=sig(q[b]),nfit=len(a),nheld=len(b),
                    groups=len(np.unique(g[a])),excluded=len(np.unique(g[b])),group_overlap=0,
                    duplicate_owners=0,coef=sig(coef),stats=sig(stats)))
            assert used.all()
            log('fitted',name,mode,role,len(ledger))
    assert len(ledger)==40
    for x in actions.values():assert np.isfinite(x).all() and x.min()>=0. and x.max()<=1.
    p=out/'actions.npz';d=out/'coefs.npz'
    packet={**original,**actions}
    npz(p,**packet);npz(d,assign=sub,**weights)
    info=dict(apparatus=sha(Path(__file__)),operator=sha(HERE/'portable/conditional_risk22.py'),
             unit='archived later development with calibration inside omitted roles',
             weights=sha(d),inputs=source,experts=STUDIES[name],conditions=name,source=INPUT,
             ownership=list(OWN),labels=False,packet=sha(p),fields={k:sig(v)for k,v in packet.items()},
             protocols=ledger,mode=['ind','joint'],groups=1322,training=OBS,
             activity='measured active incidence among historical prior positions',
             preference='expected indicator of activity divided by total active count',
             weak='measured weak incidence among historical prior positions',
             estimator='ridge logistic, inverse group size ^ .23, five partitions within each role')
    report(out/'actions.json',info)
    log('emitted',name,sha(out/'actions.json'),sha(p))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arms',nargs='+',choices=tuple(STUDIES))
    for model in p.parse_args().arms:run(model)
