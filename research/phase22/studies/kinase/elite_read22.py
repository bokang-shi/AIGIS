"""Score local kinase tournaments after verifying all four issued graphs."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
import assess22 as a
import elite22 as g
from elite22 import d,u,signed,load,sha,log,save,note,PLAN,K,START

FIT='f01aef918b2cab89b1921976b4f2d786c881d74cc43fe0a4b9cbe32f851644a4'
PRIMARY='all_head_24'
def collect(unit):
    assert sha(g.__file__)==FIT
    base,old=g.prior()
    head=np.argsort(-base['pool_joint'],1,kind='stable')[:,:K]
    data={};proof={};used=np.zeros(len(head),int)
    for fold in u.b.FOLDS:
        path=u.OUTPUT/unit/(fold+'.json')
        proof[fold]=sha(path)
        rec=signed(path,proof[fold])
        assert rec['code']['elite22.py']==FIT and rec['fold']==fold and rec['inputs']==old[fold]
        assert not rec['labels']and rec['models']==20 and rec['prior']==START and rec['plan']==sha(PLAN)
        z=load(path.with_suffix('.npz'),rec['forecast'])
        t=z.pop('idx');ids=z.pop('ids')
        with np.load(u.b.FILES/'surface.npz',allow_pickle=False)as sheet:
            np.testing.assert_array_equal(t,sheet['held_'+fold])
        np.testing.assert_array_equal(ids,head[t]);used[t]+=1
        assert len(z)==80
        for name,x in z.items():
            if name not in data:data[name]=np.full(head.shape,np.nan,'f')
            data[name][t]=x
    assert (used==1).all()and all(np.isfinite(x).all()for x in data.values())
    return base,head,data,proof
def forecasts(base,head,z,prior):
    row=np.arange(len(head))[:,None]
    start=a.std(base['pool_joint'])
    root=a.std(prior)
    def lift(centre,local,w):
        v=centre.copy()
        v[row,head]+=w*local
        return v
    scores={'previous_ensemble':base['pool_joint'],'previous_chemistry':base['prior_effect']}
    for label in ['head','all','margin','lead','quality','pocket','survive']:
        cells={};means={}
        for mode in d.ARMS:
            fields=[a.std(z[f'{mode}__{q}__{label}'])for q in d.OBJECTIVES]
            cells[mode]=fields
            means[mode]=.65*fields[0]+.35*fields[1]
        for k,local in means.items():
            scores[f'{k}_{label}_24']=lift(start,local,.24)
        kinds=['nested','aligned','projected']
        active,continuous=[np.mean([cells[k][j]for k in kinds],0)for j in (0,1)]
        local=.65*active+.35*continuous
        dev=np.std([means[k] for k in kinds],axis=0)
        weights=np.mean([z[f'{k}__active__confidence']for k in kinds],axis=0)
        conf=local/(1.+.8*dev+.2*weights)
        gap=start[row,head[:,0:1]]-start[row,head]
        middle=(1.-.70*np.exp(-np.maximum(gap,0.)))
        for strength in (.09,.16,.24,.38,.62):
            scores[f'all_{label}_{round(100*strength)}']=lift(start,local,strength)
        for key,t in [('active',active),('continuous',continuous),('agreement',conf),
                      ('middle',middle*local),('strongest',np.maximum(active,continuous)),
                      ('unanimous',np.minimum(active,continuous))]:
            scores[f'{key}_{label}']=lift(start,t,.28)
        for name,prior0 in [('original',root),('chemical',a.std(base['prior_effect'])),
                            ('paired',a.std(base['pool_light'])),('dose',a.std(base['aligned__order__strong'])),
                            ('gated',a.std(base['nested__active__gated']))]:
            scores[f'{name}_{label}_tuned']=lift(prior0,local,.24)
    # Contrasting chemical evidence on the same graph. Do not select the
    # label-reassigned field as an eligible production or development model.
    h=d.history()
    chem=h['both__effect']
    contrast=h['both__difference']
    dose=h['ensemble__combined']
    vote=a.aggregate([base[k+'__mixed']for k in ('nested','aligned','projected')])
    for w in (.10,.20,.32,.46):
        for k,field in [('effect',chem),('contrast',.68*chem+.32*contrast),
                        ('geometric',.64*chem+.36*dose),('chiral',h['chiral__effect']),
                        ('moved',h['reassigned__effect']),('scarce',.65*chem+.35*h['both__scarce'])]:
            base0=a.std(root+w*field+.20*vote)
            scores[f'{k}_{round(100*w)}_only']=base0
            scores[f'{k}_{round(100*w)}_top']=base0+scores[PRIMARY]-start
    return scores
def main(unit,folder):
    dest=u.OUTPUT/folder
    assert not (dest/'summary.json').exists()
    base,head,table,pins=collect(unit)
    ref=a.references()
    z=forecasts(base,head,table,ref['receptor'])
    # Every candidate score can be reconstructed from the released recipe,
    # previous ensemble packet, held comparisons and fixed molecular inputs.
    names=[PRIMARY,'previous_ensemble','previous_chemistry','all_all_24','all_margin_24','all_lead_24']
    pin=save(dest/'prescribed.npz',**{k:z[k]for k in names})
    proof=dict(primary=PRIMARY,program=sha(__file__),fit=FIT,inputs=pins,prior=START,plan=sha(PLAN),
               held_labels=False,output=pin,forecasts=len(z),unordered_pairs=len(head)*1128)
    comparisons=[(PRIMARY,k)for k in names[1:]+['ppb3_mean','ppb4_max','receptor','first']]
    for v in ('head','all','lead','pocket','survive'):
        for other in ('reassigned','rewired','nested','projected'):
            comparisons.append(('aligned_'+v+'_24',other+'_'+v+'_24'))
    for w in (10,20,32,46):
        comparisons.extend((f'effect_{w}_top',f'{k}_{w}_top')for k in ('moved','chiral'))
    a.evaluate(dest,z,ref,proof,comparisons)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):main(*sys.argv[1:])
