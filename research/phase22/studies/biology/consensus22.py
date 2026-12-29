"""Choose a new protected switch using aligned historical and pharmacological forecasts."""
from veto22 import h,sha,HERE,ROOT,BANK,PACK,FROM,TO,calibration,read_order,KEYS,SOURCES,ANCHOR
from early_issue22 import experts,POOL,SCHEMA
import sys
import numpy as np
PLAN=HERE/'CONSENSUS.md'


def choose(W,p,good,scheme):
    available=np.isfinite(W[0,:,:,0])
    support=available[:,FROM]&available[:,TO]&good[:,None]
    a,b,c=np.moveaxis(np.nan_to_num(W),-1,0)
    if scheme=='rotated':
        p={k:np.c_[v[:,0],np.roll(v[:,1:],3,axis=1)]for k,v in p.items()}
    def average(x):
        return x[5] if scheme=='permuted'else x[:4].mean(0)
    risk,credit,active=map(average,(a,b,c))
    if scheme=='single':risk,credit,active=p['weak'],p['preference'],p['active']
    gap=lambda v:v[:,FROM]-v[:,TO]
    earlier=np.cumsum((active+p['active'])*.5,axis=1)[:,FROM-1]
    penalty=.5*(gap(credit)+gap(p['preference']))
    loss=.5*(gap(active)+gap(p['active']))
    benefit=.5*(gap(risk)+gap(p['weak']))
    ok=support&(gap(risk)>0.)&(gap(p['weak'])>0.)
    discount=(1./(1.+FROM)-1./(1.+TO))*(1.+earlier)
    est=penalty*discount+.015*loss
    for price in (.005,.025,.075):
        merit=price*benefit-est-.00012*(TO-FROM)
        for cap in (.0,.01,.025,.05):
            for threshold in (.025,.08):
                value=np.where(ok&(loss<=cap)&(benefit>=threshold),merit,-np.inf)
                index=value.argmax(1)
                result=np.where(value.max(1)>0,index+1,0).astype('u1')
                yield f'{scheme}_{price*1000:03.0f}_{cap*1000:03.0f}_{threshold*1000:03.0f}',result


def issue(dest,unit):
    dest.mkdir(exist_ok=False,parents=True)
    source=h.OUT/'retrospective/conditioned/adapt'/unit
    cfg=h.file(h.check(source/'actions.json',SOURCES[unit]))
    assert not cfg['labels'] and cfg['operator']==sha(calibration.__file__)
    assert all(not (s['duplicate_owners'] or s['group_overlap'])for s in cfg['protocols'])
    z=h.read(h.check(source/'actions.npz',cfg['packet']))
    roster=h.read(h.check(POOL/'orders_v15.npz',SCHEMA['orders_v15']),'q','fold','axis')
    q=z['q']
    for k in ('axis','fold','q'):h.eq(roster[k],z[k])
    pool=h.read(h.check(BANK/'reconstructed.npz',PACK),'ind_orders_v14_target','joint_orders_v14_target')
    earlier=h.file(h.check(ROOT/'firstA/issued.json',ANCHOR))
    actions={};refs={};cases={}
    for i,m in enumerate(cfg['mode']):
        start=read_order(m,'target')
        cases[m]=dict(original=h.sig(start))
        field=experts(m,{'target':start},roster,refs)['target'][:,q]
        target=z['target'][:,i,:]
        h.eq(target,pool[m+'_orders_v14_target'][q])
        good,fit=calibration.reindex(target,start[q],{k:z[k][:,i,:]for k in KEYS})
        assert (~good).sum()==[50,135][i]
        for scheme in ['aligned','rotated','permuted','single']:
            for key,codes in choose(field,fit,good,scheme):
                packet=np.zeros(h.FULL,dtype='u1')
                packet[q]=codes
                actions[m+'__'+key]=packet
        print('ISSUE',m,len(actions),flush=True)
    assert refs==earlier['inputs']
    h.npz(dest/'actions.npz',**actions)
    h.report(dest/'sealed.json',dict(design=sha(PLAN),code=sha(__file__),source=SOURCES[unit],
             action=sha(dest/'actions.npz'),calibrator=cfg['operator'],experts=refs,cases=cases,labels=False))

from direct_replay22 import table,curve,paired,Audit,labels
from early_issue22 import apply


def assess(dest):
    p=h.file(dest/'sealed.json')
    assert p['code']==sha(__file__) and p['design']==sha(PLAN) and not (dest/'verified.json').exists()
    changes=h.read(h.check(dest/'actions.npz',p['action']))
    a=Audit()
    cases=[];effect=[];movements=[]
    for m in ('ind','joint'):
        x=read_order(m,'target')
        assert p['cases'][m]['original']==h.sig(x)
        original=curve(a,x)
        start=labels(a,x)
        for key,move in changes.items():
            mode,name=key.split('__')
            if m!=mode:continue
            new=apply(x,move)
            h.eq(new[:,0],x[:,0]);h.eq(np.sort(new,1),np.sort(x,1))
            now=curve(a,new)
            r=labels(a,new)
            j=np.flatnonzero(move)
            o=FROM[move[j]-1]
            count=np.bincount((start[j,o]+1).astype('i4')*3+r[j,o]+1,minlength=9)
            movements.append(dict(mode=m,rule=name,**dict(zip(['ww','wu','wa','uw','uu','ua','aw','au','aa'],count))))
            info=dict(mode=m,rule=name,moved=len(j),map10=now['ap'][a.pos,-1].mean(),
                      active=now['active'][:,2].sum(),weak=now['weak'][:,2].sum(),
                      recall=now['recall'][a.pos,2].mean(),choice=now['preference'][a.mix,9].mean(),digest=h.sig(new))
            for value in ['active','weak']:
                info['d'+value[0]]=info[value]-original[value][:,2].sum()
            cases.append(info)
            for tag in ['replay']:
                other=original if tag=='replay' else curve(a,apply(x,changes[m+'__'+tag]))
                for v,jj in [('active',2),('weak',2),('ap',9),('recall',2),('preference',9)]:
                    mask=a.pos if v in ('ap','recall')else a.mix if v=='preference'else np.ones(h.FULL,bool)
                    diff=(now[v][mask,jj].astype('d')-other[v][mask,jj])
                    res=paired(diff,a.groups[mask])
                    effect.append(dict(mode=m,rule=name,base=tag,metric=v,n=int(mask.sum()),
                              delta=res['delta'],low=res['lo'],high=res['hi'],omit_three=res['minusthree']))
            if name.endswith('_025_010_080'):
                print(m,name,len(j),info['da'],info['dw'],info['map10'],flush=True)
    rec={k:table(dest,k,v)for k,v in [('scores',cases),('changes',movements),('paired',effect)]}
    h.report(dest/'verified.json',dict(locked=sha(dest/'sealed.json'),grader=sha(__file__),tables=rec,
             roster=h.BANK,development=True,production=False,reserved=False))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    dest=ROOT/sys.argv[1]
    if not (dest/'sealed.json').exists():issue(dest,sys.argv[2])
    assess(dest)
