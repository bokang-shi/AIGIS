"""Retain or veto an earlier exchange using group-excluded measured-response forecasts."""
import sys
import numpy as np
from direct_replay22 import h,sha,HERE,table,curve,paired,Audit,labels
from first_issue22 import ROOT,ANCHOR
from early_issue22 import BANK,PACK,FROM,TO,apply,read_order
import conditional_risk22 as calibration
PLAN=HERE/'VETO.md'
ANCHORS={'ind':'council_120_050','joint':'mean_080_015'}
SOURCES={'prior':'91d140305b4dc32bbbf515221e0e6d2af34505decfdf1e9e77aa3a3f13eaabe1'}
KEYS=('active','preference','weak')


def issue(dest,unit):
    dest.mkdir(exist_ok=False,parents=True)
    source=h.OUT/'retrospective/conditioned/adapt'/unit
    cfg=h.file(h.check(source/'actions.json',SOURCES[unit]))
    assert not cfg['labels'] and cfg['operator']==sha(calibration.__file__)
    assert cfg['mode']==['ind','joint'] and len(cfg['protocols'])==40
    assert all(not (v['duplicate_owners'] or v['group_overlap'])for v in cfg['protocols'])
    z=h.read(h.check(source/'actions.npz',cfg['packet']))
    q=z['q'];idx=np.arange(len(q))
    h.eq(q,np.delete(np.arange(h.N),15874))
    pool=h.read(h.check(BANK/'reconstructed.npz',PACK),'ind_orders_v14_target','joint_orders_v14_target')
    main=ROOT/'firstA'
    earlier=h.file(h.check(main/'issued.json',ANCHOR))
    actions={};entries={}
    for i,m in enumerate(cfg['mode']):
        start=read_order(m,'target')
        target=z['target'][:,i,:]
        h.eq(target,pool[m+'_orders_v14_target'][q])
        current=start[q]
        forecast={k:z[k][:,i,:]for k in KEYS}
        good,fit=calibration.reindex(target,current,forecast)
        assert np.count_nonzero(~good)==[50,135][i]
        choices=h.read(h.check(main/(m+'_target.npz'),earlier['policies'][m+'_target']))
        def store(key,codes):
            assert codes.shape==(h.FULL,)
            changes=np.flatnonzero(codes)
            assert np.isin(changes,q[good]).all()
            actions[m+'__'+key]=codes.copy()
        a=calibration.propose(target,current,forecast)
        d=(a!=current)
        left=d[:,1:3].argmax(1)+1;right=d[:,3:].argmax(1)+3
        codes=np.zeros(h.FULL,'u1')
        codes[q]=np.where(d.any(1),1+7*(left-1)+(right-3),0)
        h.eq(apply(start,codes)[q],a)
        store('direct',codes)
        names={'guard':ANCHORS[m],'fixed':'council_120_025','open':'mean_080_050'}
        entries[m]=dict(eligible=int(good.sum()),names=names,original=h.sig(start))
        for label,key in names.items():
            before=choices[key].copy()
            codes=before[q].copy()
            codes[~good]=0
            before[q]=codes
            store(label,before)
            left=FROM[codes.astype('i4')-1];right=TO[codes.astype('i4')-1]
            for typ in ('aligned','rotated'):
                values=fit if typ=='aligned'else {k:np.c_[v[:,0],np.roll(v[:,1:],3,axis=1)]for k,v in fit.items()}
                diff={k:v[idx,left]-v[idx,right]for k,v in values.items()}
                for cost in [0.,.01,.025,.05,.1]:
                    for metric in ['active','preference']:
                        keep=(diff[metric]<=cost)&(diff['weak']>0)
                        out=before.copy()
                        out[q[~keep]]=0
                        store(f'{label}_{typ}_{metric}_{int(round(cost*1000)):03d}',out)
    h.npz(dest/'actions.npz',**actions)
    h.report(dest/'sealed.json',dict(design=sha(PLAN),code=sha(__file__),source=SOURCES[unit],
             action=sha(dest/'actions.npz'),calibrator=cfg['operator'],cases=entries,labels=False))


def assess(dest):
    p=h.file(dest/'sealed.json')
    assert p['code']==sha(__file__) and p['design']==sha(PLAN) and not (dest/'verified.json').exists()
    changes=h.read(h.check(dest/'actions.npz',p['action']))
    a=Audit()
    cases=[];effect=[];movements=[]
    for m in ANCHORS:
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
            for tag in dict.fromkeys(['replay',name.split('_')[0]]):
                other=original if tag=='replay' else curve(a,apply(x,changes[m+'__'+tag]))
                for v,jj in [('active',2),('weak',2),('ap',9),('recall',2),('preference',9)]:
                    mask=a.pos if v in ('ap','recall')else a.mix if v=='preference'else np.ones(h.FULL,bool)
                    diff=(now[v][mask,jj].astype('d')-other[v][mask,jj])
                    res=paired(diff,a.groups[mask])
                    effect.append(dict(mode=m,rule=name,base=tag,metric=v,n=int(mask.sum()),
                              delta=res['delta'],low=res['lo'],high=res['hi'],omit_three=res['minusthree']))
            if name in ('guard','guard_aligned_active_025','direct','guard_rotated_active_025'):
                print(m,name,len(j),info['da'],info['dw'],info['map10'],flush=True)
    rec={k:table(dest,k,v)for k,v in [('scores',cases),('changes',movements),('paired',effect)]}
    h.report(dest/'verified.json',dict(locked=sha(dest/'sealed.json'),grader=sha(__file__),tables=rec,
             roster=h.BANK,development=True,production=False,reserved=False))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    dest=ROOT/sys.argv[1]
    if not (dest/'sealed.json').exists():issue(dest,sys.argv[2])
    assess(dest)
