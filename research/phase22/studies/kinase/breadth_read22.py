"""Locked broad-response conditioning, counterfactual gates and panel readout."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr, rankdata
from threadpoolctl import threadpool_limits
import breadth22 as b
import elite_read22 as e
from breadth22 import log,sha,note,signed,save,load,u,PLAN,ARMS,SEEDS
from elite_read22 import a
FIT='32a27e99b7b18a13f5190ccd853ac95ab39f4dd8ef08374f9ea66f5323c98ba5'
OLD='95219baed808c2b17d16b96a747aa7b87f9ca2d994a53e79ba2c95dab37558a2'
MAIN='aligned_gate_28'
def read(source):
    assert sha(b.__file__)==FIT and sha(e.__file__)==OLD
    raw={};locks={};used=np.zeros(947,int)
    for fold in u.b.FOLDS:
        path=u.OUTPUT/source/(fold+'.json')
        locks[fold]=sha(path)
        rec=signed(path,locks[fold])
        assert rec['fold']==fold and not rec['labels'] and not rec['mask']
        assert rec['code']['breadth22.py']==FIT and rec['plan']==sha(PLAN)
        assert len(rec['models'])==b.EXPECTED and rec['inputs']==[u.SCREEN,u.NESTED,u.DOSE,b.duel.PINS]
        for k,h in rec['models'].items():assert sha(u.MODEL/source/fold/k)==h
        x=load(path.with_suffix('.npz'),rec['forecast'])
        idx=x.pop('idx')
        with np.load(u.b.FILES/'surface.npz',allow_pickle=False)as z:
            np.testing.assert_array_equal(z['held_'+fold],idx)
        used[idx]+=1
        for key,v in x.items():
            if key not in raw:raw[key]=np.full((947,)+v.shape[1:],np.nan,'f')
            raw[key][idx]=v
    assert len(raw)==b.EXPECTED and (used==1).all() and all(np.isfinite(t).all()for t in raw.values())
    def avg(name):return np.mean([raw[f'{name}_{sd}']for sd in SEEDS],0)
    fields={name:avg(name)for name in ['broad','fraction']+[a+'_'+c for a in ARMS for c in ['hit','dose']]}
    return fields,locks
def gates(t):
    return .5*t['broad']+.5*expit(2.5*(t['fraction']-np.log(.035)))
def assemble(prev,fields):
    z={'tournament':prev['gated_head_tuned'],'mean_margin':prev['dose_margin_tuned']}
    score=a.std(z['tournament'])
    gate=gates(fields)[:,None]
    group={'gate':gate,'fixed':np.full_like(gate,.5),'reverse':1.-gate,'hard':(gate>=.55).astype('f')}
    for mode in ARMS:
        x=a.std(fields[mode+'_hit'])
        y=a.std(fields[mode+'_dose'])
        p=.5*(x+y)
        z[mode+'_bare']=p
        for name,g in group.items():
            for scale in [.12,.28,.50]:
                z[mode+'_'+name+'_'+str(round(100*scale))]=score+scale*g*p
        if mode!='aligned':continue
        for label,spec in [('active',x),('dose',y),('margin',a.std(z['mean_margin'])),('average',.55*p+.45*a.std(z['mean_margin']))]:
            for amount in (.15,.32,.60):
                z[label+'_change_'+str(round(100*amount))]=score+amount*gate*spec
        ranks=np.argsort(np.argsort(-score,axis=1,kind='stable'),axis=1,kind='stable')
        for amt in (.18,.36,.70):
            for key,v in [('smooth',p),('contrast',a.std(x-y)),('dose',y),('active',x)]:
                # Preserve the largest margins while permitting outside movement.
                gap=np.maximum(0.,score.max(1,keepdims=True)-score)
                z[key+'_gap_'+str(round(100*amt))]=score+amt*gate*v*(1.-np.exp(-gap))
                z[key+'_entry_'+str(round(100*amt))]=score+amt*gate*v*expit(.42*(ranks-5.))
    return z
def main(source,root):
    fields,hashes=read(source)
    base,head,table,pins=e.collect('kEliteA')
    ref=a.references()
    prev=e.forecasts(base,head,table,ref['receptor'])
    dest=u.OUTPUT/root;assert not (dest/'summary.json').exists()
    estimates=assemble(prev,fields)
    keys=[MAIN,'narrow_gate_28','aligned_fixed_28','aligned_reverse_28',
          'aligned_hard_28','reassigned_gate_28','uncoupled_gate_28','tournament','mean_margin']
    stamp=save(dest/'forecasts.npz',breadth=gates(fields),**{k:estimates[k]for k in keys})
    proof=dict(primary=MAIN,program=sha(__file__),fit=FIT,inputs=hashes,prior=pins,plan=sha(PLAN),
               held_labels=False,output=stamp,forecasts=len(estimates),fits=b.EXPECTED*len(hashes))
    contrast=[(MAIN,k)for k in keys[1:]+['ppb3_mean','ppb4_max','receptor']]
    order,pred=a.evaluate(dest,estimates,ref,proof,contrast)
    d=u.observed()
    y=d.y[:,d.published]
    n=np.isfinite(y).sum(1)
    hit=(y>65).sum(1)
    gate=gates(fields)
    rows=[];bands=[]
    for panel in list(u.b.STUDIES)+['six']:
        valid=(d.study==panel if panel!='six'else n>=0)&(n>0)
        value=gate[valid];label=hit[valid]>=5
        n1=label.sum();n0=len(label)-n1
        auc=(rankdata(value)[label].sum()-n1*(n1+1)/2)/(n0*n1)if n1*n0 else 'NA'
        corr=float(spearmanr(value,hit[valid]/n[valid]).statistic)
        if not np.isfinite(corr):corr='NA'
        rows.append(dict(study=panel,n=len(value),broad=n1,auroc=auc,rho=corr,mean=value.mean()))
    per={}
    for k in list(dict.fromkeys(keys+order+['ppb3_mean','ppb4_max','receptor'])):
        _,per[k]=u.b.series([],d.y,pred[k],d.published,d.study,k)
    for panel,t in [('pkis1',d.study=='pkis1'),('six',n>0)]:
        for label,mask in [('single',hit==1),('two_four',(hit>=2)&(hit<=4)),('broad',hit>=5),
                             ('predicted',gate>=.55),('below',gate<.55)]:
            idx=t&mask
            if not (idx&(hit>0)).any():continue
            for key,v in per.items():
                bands.append(dict(study=panel,stratum=label,method=key,groups=len(np.unique(d.group[idx])),
                                 **u.b.summary(v[idx])))
    mark=signed(dest/'summary.json',sha(dest/'summary.json'))
    for k,r in [('breadth',rows),('bands',bands)]:
        p=dest/(k+'.tsv');u.b.table(p,r);mark['tables'][k]=sha(p)
    log('DIAGNOSIS',rows[0],note(dest/'complete.json',mark))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):main(*sys.argv[1:])
