"""Evaluate sealed early-exchange decisions on approved original development data."""
import sys
import numpy as np
from direct_replay22 import Audit, h, sha, table, HERE, paired, labels, bands, curve
from early_issue22 import ROOT, PACK, BANK, MODES, PRIMARY, FROM, TO, read_order, apply


def evaluate(dest):
    assert not (dest/'verified.json').exists()
    issue=dest/'issued.json'
    note=h.file(issue)
    assert not note['labels'] and note['program']==sha(HERE/'early_issue22.py')
    assert note['prior']==PACK and note['plan']==sha(HERE/'EARLY.md')
    trials={k:h.read(h.check(dest/(k+'.npz'),pin))for k,pin in note['policies'].items()}
    a=Audit()
    scopes=bands(a)
    summary=[];details=[];flow=[]
    for m in MODES:
        target=read_order(m,'target')
        old=h.read(h.check(BANK/'reconstructed.npz',PACK),m+'_xx')[m+'_xx']
        previous=curve(a,old)
        peak=curve(a,target)
        xx=previous['ap'][a.pos,9].mean()
        lifted=peak['ap'][a.pos,9].mean()-xx
        assert lifted>0
        for field in ['balanced','target']:
            joint_id=m+'_'+field
            data=trials[joint_id]
            base=read_order(m,field)
            spec=curve(a,base)
            y=labels(a,base)
            review={}
            for alg,codes in data.items():
                assert codes.shape==(h.FULL,)and codes.max()<=14 and not codes[h.N:].any()
                assert not codes[15874]
                moving=np.flatnonzero(codes)
                first=FROM[codes[moving]-1]
                second=TO[codes[moving]-1]
                c=apply(y,codes)
                positive=c==1
                weak=c==-1
                cum=np.cumsum(positive,1);wcum=np.cumsum(weak,1)
                ap=(positive*cum/(1+np.arange(10))).sum(1)/np.maximum(a.yes,1)
                pref=((positive*(a.no[:,None]-wcum)).sum(1)+
                      .5*(a.yes-cum[:,9])*(a.no-wcum[:,9]))/np.maximum(1,a.yes*a.no)
                delta=paired((ap-spec['ap'][:,9])[a.pos],a.groups[a.pos])
                score=ap[a.pos].mean()
                ma=int(cum[:,2].sum())
                mw=int(wcum[:,2].sum())
                assert np.array_equal(cum[:,9],spec['active'][:,9])
                assert np.array_equal(wcum[:,9],spec['weak'][:,9])
                source=y[moving,first]
                replacement=y[moving,second]
                counts=np.bincount(3*(source.astype('i')+1)+replacement+1,minlength=9)
                row=dict(mode=m,start=field,rule=alg,changes=len(moving),map10=score,choice=pref[a.mix].mean(),
                         active2=cum[:,1].sum(),weak2=wcum[:,1].sum(),active3=ma,weak3=mw,
                         hit3=(cum[a.pos,2]>0).mean(),recall3=(cum[a.pos,2]/a.yes[a.pos]).mean(),
                         delta=delta['delta'],lo=delta['lo'],hi=delta['hi'],
                         retained=(score-xx)/lifted,vs_xx=score-xx,vs_peak=score-xx-lifted,
                         da3=ma-int(previous['active'][:,2].sum()),dw3=mw-int(previous['weak'][:,2].sum()),
                         order=h.sig(apply(base,codes)))
                summary.append(row)
                for pos,n in enumerate(counts):
                    flow.append(dict(mode=m,start=field,rule=alg,
                                     leaves=('weak','unmeasured','active')[pos//3],
                                     enters=('weak','unmeasured','active')[pos%3],n=int(n)))
                review[alg]=row
            pool=[r for r in review.values()if r['rule'].split('_')[0]in ('council','mean','full')]
            subset=[r for r in pool if r['retained']>=.95 and r['dw3']<=0 and r['da3']>=0]
            budget=[r for r in pool if r['retained']>=.95]
            tags={PRIMARY,'opposite_120_025','displaced_120_025','early_120_025',
                  'full_120_025','without_120_025','swap_120_025','mean_120_025'}
            if subset:tags.add(max(subset,key=lambda r:r['map10'])['rule'])
            if budget:tags.add(min(budget,key=lambda r:r['weak3'])['rule'])
            tags.add(max(pool,key=lambda r:r['map10'])['rule'])
            for key in sorted(tags):
                new=apply(base,data[key])
                h.eq(new[:,0],base[:,0]);h.eq(np.sort(new,1),np.sort(base,1))
                result=curve(a,new)
                assert abs(result['ap'][a.pos,9].mean()-review[key]['map10'])<1.e-11
                assert abs(result['preference'][a.mix,9].mean()-review[key]['choice'])<1.e-11
                for basis,b in [('start',spec),('xx',previous),('peak',peak)]:
                    for part,mask in scopes.items():
                        if part!='all'and (basis!='start'or key!=PRIMARY):continue
                        for j,name in [(2,'active'),(2,'weak'),(2,'recall'),(9,'ap'),(9,'preference')]:
                            keep=mask.copy()
                            if name in ('recall','ap'):keep &= a.pos
                            if name=='preference':keep &= a.mix
                            if not keep.any():continue
                            scale=keep.sum()if name in ['active','weak']else 1.
                            v=result[name][keep,j].astype(float)
                            u=b[name][keep,j].astype(float)
                            d=paired(v-u,a.groups[keep])
                            details.append(dict(mode=m,start=field,rule=key,ref=basis,scope=part,k=j+1,
                                            metric=name,n=int(keep.sum()),groups=d['groups'],before=u.mean()*scale,
                                            after=v.mean()*scale,delta=d['delta']*scale,lo=d.get('lo',np.nan)*scale,
                                            hi=d.get('hi',np.nan)*scale,omit_three=d.get('minusthree',np.nan)*scale))
            print(joint_id,'primary',review[PRIMARY]['map10'],review[PRIMARY]['da3'],review[PRIMARY]['dw3'],
                  'feasible',len(subset),flush=True)
    stamps={k:table(dest,k,rows)for k,rows in [('policies',summary),('flow',flow),('effects',details)]}
    h.report(dest/'verified.json',dict(issued=sha(issue),grader=sha(__file__),development=h.BANK,
              scores=stamps,reserved=False,production=False,primary=PRIMARY))
    print(sha(dest/'verified.json'))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    evaluate(ROOT/sys.argv[1])
