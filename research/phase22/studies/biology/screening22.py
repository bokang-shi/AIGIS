"""Reconstruct an explicit set of screening choices after development exploration.

The order edits are applied only at the originally addressed positions.
When a position no longer has the original protein, skip that edit.
Later decisions cannot create an unmeasured extra place in the list.
"""
import sys
import numpy as np
from direct_replay22 import h,sha,table,curve,paired,Audit,bands
from first_issue22 import baseline,ROOT,place
from early_issue22 import BANK,PACK,LOCK,apply,read_order
from compose22 import SEALS,LEADER
VETO='3105ff59122bb97669dc9ff8a639f77519e228c9934592ac8abbcf45ad40e9e2'
NAMES={
    'ind':{'primary':'guard_aligned_active_025','budget':'open_aligned_preference_025'},
    'joint':{'primary':'guard_aligned_active_025','budget':'open_aligned_preference_010',
             'high':'open_aligned_preference_000','moderate':'open_aligned_active_010'}}
TAIL={'ind':{'maximum':'plain_10_margin','cautious':'plain_35_protected'},
      'joint':{'maximum':'plain_10_yield','cautious':'margin_35_evidence'}}


def compose(dest):
    dest.mkdir(exist_ok=False,parents=True)
    for unit,pin in SEALS.items():
        d=ROOT/unit
        memo=h.file(h.check(d/'verified.json',pin))
        h.check(d/('locked.json' if unit=='admitC' else 'sealed.json'),memo.get('seal',memo.get('locked')))
    prior=h.file(h.check(BANK/'locked.json',LOCK))
    anchors=h.read(h.check(BANK/'reconstructed.npz',PACK),'ind_xx','joint_xx')
    joins=h.file(ROOT/'admitC/locked.json')['receipts']
    lead=h.file(ROOT/'firstOld2/sealed.json')['forecasts']['aSizeJ2']
    flags=h.read(h.check(ROOT/'firstOld2/aSizeJ2.npz',lead['actions']),LEADER)[LEADER]
    assert flags.max()==1 and np.count_nonzero(flags)==3
    src=ROOT/'vetoA'
    receipt=h.file(h.check(src/'verified.json',VETO))
    package=h.file(h.check(src/'sealed.json',receipt['locked']))
    edits=h.read(h.check(src/'actions.npz',package['action']))
    issued={};conflicts={}
    for m in NAMES:
        ref=baseline(m)
        key=m+'_xx'
        assert h.sig(anchors[key])==prior['orders'][key]
        issued[key]=anchors[key]
        original=read_order(m,'target')
        issued[m+'_replay']=original
        issued[m+'_reference']=ref
        stamp=joins[m]
        assert stamp['before']==h.sig(ref)
        actions=h.read(h.check(ROOT/'admitC'/(m+'.npz'),stamp['actions']))
        for case,early in NAMES[m].items():
            x=apply(original,edits[m+'__'+early])
            h.eq(np.sort(x,1),np.sort(ref,1))
            for use in range(1+int(m=='joint')):
                tag=m+'_'+case+('_rescue' if use else '')
                if use:
                    eligible=(ref[:,:2]==x[:,:2]).all(1)
                    y=place(x,np.where(eligible,flags,0))
                    conflicts[tag]=int(np.count_nonzero(flags[~eligible]))
                else:y=x
                issued[tag]=y
                for name,policy in TAIL[m].items():
                    i,j,t=actions[policy].T
                    mask=ref[i,j]==y[i,j]
                    label=tag+'_'+name
                    conflicts[label]=int((~mask).sum())
                    i,j,t=i[mask],j[mask],t[mask]
                    assert len(i)==len(set(i))and i.max()<h.N and 15874 not in i
                    z=y.copy();z[i,j]=t
                    h.eq(z[:,:3],y[:,:3])
                    assert (np.diff(np.sort(z,axis=1),axis=1)>0).all()
                    issued[label]=z
    h.npz(dest/'orders.npz',**issued)
    h.report(dest/'locked.json',dict(inputs=SEALS,program=sha(__file__),post_selection=True,
             veto=VETO,skipped=conflicts,orders={k:h.sig(x)for k,x in issued.items()},
             packet=sha(dest/'orders.npz'),labels=False))


def review(dest):
    proof=h.file(dest/'locked.json')
    assert proof['program']==sha(__file__) and not (dest/'verified.json').exists()
    q=h.read(h.check(dest/'orders.npz',proof['packet']))
    a=Audit()
    summary=[];comparisons=[];subgroups=[];metrics={}
    for k,x in q.items():
        assert h.sig(x)==proof['orders'][k]
        h.checkorder(x,np.flatnonzero(a.ok))
        u=curve(a,x)
        metrics[k]=u
        s=a.summary(a.flags(x))
        assert abs(s['map10']-u['ap'][a.pos,9].mean())<1.e-12
        summary.append(dict(policy=k,**s,digest=h.sig(x)))
    for k,x in q.items():
        m=k.split('_')[0]
        u=metrics[k]
        for base in [m+'_xx',m+'_reference',m+'_replay']:
            if k==base:continue
            v=metrics[base]
            for cutoff in (1,3,10):
                j=cutoff-1
                row=dict(policy=k,control=base,k=cutoff,changed=(x[:,:cutoff]!=q[base][:,:cutoff]).any(1).sum(),
                         da=(u['active']-v['active'])[:,j].sum(),dw=(u['weak']-v['weak'])[:,j].sum())
                for name in ('ap','recall','hit','preference'):
                    mask=a.mix if name=='preference' else a.pos
                    diff=(u[name]-v[name])[mask,j]
                    effect=paired(diff,a.groups[mask])
                    row.update({name+'_'+key:effect[key]for key in ('delta','lo','hi','minusthree')})
                comparisons.append(row)
                if cutoff!=10:continue
                for label,scope in bands(a).items():
                    mask=scope&a.pos
                    if not mask.any():continue
                    diff=(u['ap']-v['ap'])[mask,9]
                    eff=paired(diff,a.groups[mask])
                    subgroups.append(dict(policy=k,control=base,group=label,n=mask.sum(),
                                 delta=eff['delta'],lo=eff['lo'],hi=eff['hi'],
                                 da=(u['active']-v['active'])[scope,j].sum(),dw=(u['weak']-v['weak'])[scope,j].sum()))
    rec={k:table(dest,k,v) for k,v in [('scores',summary),('effects',comparisons),('subgroups',subgroups)]}
    h.report(dest/'verified.json',dict(locked=sha(dest/'locked.json'),labels=h.BANK,grader=sha(__file__),
             tables=rec,production=False,reserved=False,post_selection=True))
    print('VERIFIED',sha(dest/'verified.json'))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    path=ROOT/sys.argv[1]
    if not (path/'locked.json').exists():compose(path)
    review(path)
