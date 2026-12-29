"""Compose previously selected disjoint edits, then regrade complete lists.

This is an exploratory, post-selection replay. The nominal uncertainty intervals
do not include model or policy selection. No further fitting occurs here.
"""
import sys
import numpy as np
from direct_replay22 import h, sha, table, curve, paired, Audit, bands
from first_issue22 import baseline, ROOT, place
from early_issue22 import BANK, PACK, LOCK, apply, read_order

SEALS = dict(firstCompare2='eaecd7476ee4f367b40b0d493c0c61776f5e4e293007c2b841bf67bc84855b24',
             firstOld2='173338a2d01dff8b08e3bc4b0f5ca01a4a8f6e4e0fca297b75522c0f8c30b1ac',
             admitC='e9d3b4865321729634178af8d4dea42f3685d153f8d5093d1012440749b3f8e6')
RECRUIT = {'ind':['plain_00_margin','plain_10_margin','plain_35_protected'],
           'joint':['plain_00_yield','plain_10_yield','margin_35_evidence']}
LEADER = 'isolated_council_2_200_rescue'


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
    issued={}
    for m in RECRUIT:
        ref=baseline(m)
        key=m+'_xx'
        assert h.sig(anchors[key])==prior['orders'][key]
        issued[key]=anchors[key]
        issued[m+'_replay']=read_order(m,'target')
        issued[m+'_reference']=ref
        stamp=joins[m]
        assert stamp['before']==h.sig(ref)
        actions=h.read(h.check(ROOT/'admitC'/(m+'.npz'),stamp['actions']))
        for switch in range(1+int(m=='joint')):
            tag=m+('_leader' if switch else '_reference')
            view=place(ref,flags) if switch else ref
            issued[tag]=view
            for policy in RECRUIT[m]:
                i,j,t=actions[policy].T
                assert j.min()>=3 and j.max()<10
                assert len(i)==len(set(i)) and i.max()<h.N and 15874 not in i
                rev=view.copy()
                rev[i,j]=t
                assert (np.diff(np.sort(rev,axis=1),axis=1)>0).all()
                assert ((rev!=view).any(axis=1)).sum()==len(i)
                if switch:
                    h.eq(rev,place(issued[m+'_reference_'+policy],flags))
                issued[tag+'_'+policy]=rev
    h.npz(dest/'orders.npz',**issued)
    h.report(dest/'locked.json',dict(inputs=SEALS,program=sha(__file__),post_selection=True,
             orders={k:h.sig(x)for k,x in issued.items()},packet=sha(dest/'orders.npz'),labels=False))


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
