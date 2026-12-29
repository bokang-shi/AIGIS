"""Locate return and weak costs by within-target historical similarity.

Post-issue accounting, no estimation, across the approved later roster. AP
credit for each measured event includes the rank and cumulative precision
in the actual issued list. Contributions add to overall MAP differences.
"""
import os,sys,csv,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import chemical_common20 as fixed
from chemical_common20 import io,sha,sig,demand,audited

HISTORY='229a149694bb1f7d22a834eb20ec9170be12dc72bd8d637ad168a62d7d6fd233'
SOURCE='ceeb339e09d74de31ba0bae4e3a37c61dfc9d3c7708996fb7616f184cb05a64f'
FOCUS='nAxisFixedB/ae372b33df278974/346430.pbs-8'
LOCK='29484a2bb7439d3e215e5d68e4741057f5bf9c7c5430a92f9303a4016d00fe21'


def historical():
    path=Path(__file__).resolve().parents[1]/'biology'
    demand(sha(path/'attribution20.py')==HISTORY and sha(path/'closest20.cpp')==SOURCE,
           'Unverified distance rule')
    sys.path.insert(0,str(path))
    import attribution20 as archive
    demand(sha(archive.__file__)==HISTORY,'Library mismatch')
    return archive


def bind():
    source=io.HOME/fixed.SOURCE
    item,q,fold,eligible,methods,pools=audited.receipt(fixed.SOURCE,fixed.PIN)
    with np.load(source/'orders.npz',allow_pickle=False) as z:
        margins={name:z['logits_'+name]for name in item['channels']}
    demand(all(sig(x)==item['keys']['logits_'+a]for a,x in margins.items()),'Inconsistent margins')
    stamp=io.note(io.HOME/FOCUS/'summary.json',LOCK)
    cases=io.note(io.HOME/FOCUS/'locked.json',stamp['locked'])
    demand(stamp['all_shared'] and stamp['script']==sha(fixed.__file__),'Common offer control')
    ref=io.note(io.HOME/fixed.READ/'summary.json',fixed.PRIOR)
    check=io.HOME/fixed.READ/'metrics.tsv'
    demand(sha(check)==ref['tables']['metrics'],'Inconsistent score table')
    with check.open()as fd:
        prior={r['method']:r for r in csv.DictReader(fd,delimiter='\t')}
    groups=[]
    for i,(a,b,w) in enumerate(fixed.PAIRS):
        if w!=112:continue
        c,rc,ix,u,v=fixed.shared(a,b,w,margins,pools,methods)
        demand(rc==cases['tests'][i]and len(ix)==len(q),'Changed decisions')
        groups.append((a,b,u,v))
    return q,fold,eligible,groups,prior


def measures(d,rows,t,ranking):
    n=len(ranking)
    y=d['y'][np.arange(n)[:,None],ranking]
    yes=y>0
    credit=yes*yes.cumsum(1)/np.arange(1,11)/np.maximum(d['n'][:n,None],1)
    position=np.zeros((n,d['y'].shape[1]),'i1')
    position[np.arange(n)[:,None],ranking]=np.arange(1,11)
    rank=position[rows,t]
    ap=credit[rows,np.maximum(rank.astype(int)-1,0)]*(rank>0)
    np.testing.assert_allclose(ap.sum(),credit.sum(),rtol=0,atol=1.e-8)
    demand(not ap[d['y'][rows,t]<=0].any(),'Nonactive AP credit')
    return rank,ap


def run():
    dst=io.directory(io.HOME/io.token())
    q,fold,eligible,comparisons,ref=bind()
    history=historical()
    d,_,_,_=history.reopen()
    for x,y in [(q,d['q'][:len(q)]),(fold,d['fold'][:len(q)]),(eligible,d['axis'])]:
        np.testing.assert_array_equal(x,y)
    cells,checks=history.identify(d)
    a,b,n,x,y=cells.T
    inside=np.isin(b,eligible)
    active=d['y'][a,b]>0
    support=np.select([~inside,n==0,n<20,n<100,n<500],['outside','0','1-19','20-99','100-499'],'500+')
    sim=np.select([~inside,n==0,x*10<y*3,x*2<y,x*10<y*7],
                  ['outside','none','<0.30','0.30-0.50','0.50-0.70'],'>=0.70')
    demand(np.sum(active&(sim=='<0.30'))==5266,'Different nearest-neighbor partition')
    total=len(q)
    subset=a<total
    rows,t,active,support,sim=[v[subset]for v in(a,b,active,support,sim)]
    np.testing.assert_array_equal(np.column_stack((rows,t)),np.transpose(np.nonzero(d['y'][:total])))
    pos=d['n'][:total]>0
    demand((total,int(pos.sum()),int(active.sum()),len(active)-int(active.sum()))==
           (18323,14631,18125,13099),'Changed development population')
    bins=[('all',np.full(len(sim),'all')),('nearest',sim),('donors',support)]
    rows_out=[]
    def interval(values,pick):
        z=values[pick]
        k,lo,hi,drop_min,drop_max=history.ci(z,d['g'][:total][pick])
        return dict(mean=float(z.mean()),groups=k,low=lo,high=hi,minimum_omission=drop_min,maximum_omission=drop_max)
    def delta(w):
        return np.bincount(rows,weights=w,minlength=total)
    for left,right,u,v in comparisons:
        for case in ('full','common'):
            after,a1=measures(d,rows,t,u[case])
            before,a0=measures(d,rows,t,v[case])
            if case=='full':
                for label,r,ap in [(left,after,a1),(right,before,a0)]:
                    np.testing.assert_allclose(float(ref[label]['map10']),ap.sum()/pos.sum(),rtol=0,atol=3e-13)
                    for key,mark in [('active',active),('weak',~active)]:
                        demand((mark&(r>0)).sum()==int(ref[label][key+'10'])
                          and (mark&(r==1)).sum()==int(ref[label][key+'1']),'Inconsistent returns')
            for section,strata in bins:
                for label in sorted(np.unique(strata)):
                    mask=strata==label
                    r=dict(method=left,reference=right,case=case,section=section,slice=label)
                    for end,name in [(1,'first'),(10,'ten')]:
                        p=(after>0)&(after<=end)
                        h=(before>0)&(before<=end)
                        for status,truth in [('active',active),('weak',~active)]:
                            bit=mask&truth
                            s=status+'_'+name
                            r[status+'_events']=int(bit.sum())
                            r[s+'_after']=int((p&bit).sum())
                            r[s+'_before']=int((h&bit).sum())
                            r[s+'_entered']=int((p&~h&bit).sum())
                            r[s+'_lost']=int((~p&h&bit).sum())
                    dr=interval(delta((a1-a0)*mask),pos)
                    r.update(ap_after=float(a1[mask].sum()/pos.sum()),ap_before=float(a0[mask].sum()/pos.sum()),**dr)
                    rows_out.append(r)
    table=dst/'events.tsv'
    with table.open('x',newline='')as fd:
        output=csv.DictWriter(fd,fieldnames=list(rows_out[0]),delimiter='\t',lineterminator='\n')
        output.writeheader()
        output.writerows(rows_out)
    state=dict(source=fixed.PIN,comparisons=LOCK,score=fixed.PRIOR,script=sha(__file__),
        attribution=HISTORY,closest=SOURCE,distance_checks=checks,all_cells=len(cells),
        computed=sig(cells),events=len(rows),late=total,positives=int(pos.sum()),remote_all=5266,
        profiles=history.HISTORIES,reference=history.PROOF,chemistry=history.FP,
        aggregate=sha(table),lines=len(rows_out),exploratory=True,fit=False)
    print('Historical distances',io.save(dst/'summary.json',state),len(rows_out),flush=True)


if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run()
