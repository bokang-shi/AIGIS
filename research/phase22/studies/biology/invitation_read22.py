"""Quantify net admission effects, distinguishing measured weak and untested."""
from direct_replay22 import Audit, paired, table, labels, curve, sha, h, HERE
from first_issue22 import baseline, ROOT
import sys
import numpy as np


def review(root):
    meta=h.file(root/'locked.json')
    assert not meta['labels'] and meta['script']==sha(HERE/'invitation_issue22.py')
    assert not (root/'verified.json').exists()
    packets={m:h.read(h.check(root/(m+'.npz'),note['actions']))for m,note in meta['receipts'].items()}
    a=Audit()
    results=[];joint=[]
    for m,records in packets.items():
        old=baseline(m)
        assert h.sig(old)==meta['receipts'][m]['before']
        before=labels(a,old)
        base=curve(a,old)
        high=base['ap'][a.pos,9].mean()
        for name,tx in records.items():
            idx,j,target=tx.T
            assert (idx<h.N).all() and not np.isin(15874,idx)
            assert len(np.unique(idx))==len(idx)
            assert (j>=3).all()and j.max(initial=0)<=9
            arr=old.copy()
            arr[idx,j]=target
            assert (np.diff(np.sort(arr[idx],1),axis=1)>0).all()
            address=idx.astype('i8')*h.P+target
            value=np.isin(address,a.acc[0]).astype('i1')-np.isin(address,a.acc[1]).astype('i1')
            first=before[idx,j]
            values=before.copy()
            values[idx,j]=value
            active=(values==1)
            neg=(values==-1)
            after=np.cumsum(active,axis=1)
            bad=np.cumsum(neg,axis=1)
            ap=((after*active)/np.arange(1,11)).sum(1)/np.maximum(a.yes,1)
            pref=((active*(a.no[:,None]-bad)).sum(1)+
                 .5*(a.yes-after[:,9])*(a.no-bad[:,9]))/np.maximum(1,a.yes*a.no)
            p=paired((ap-base['ap'][:,9])[a.pos],a.groups[a.pos])
            row=dict(mode=m,policy=name,moved=len(idx),map10=ap[a.pos].mean(),
                     delta=p['delta'],lo=p['lo'],hi=p['hi'],omit_three=p['minusthree'],
                     recall=np.mean(after[a.pos,9]/a.yes[a.pos]),preference=pref[a.mix].mean(),
                     active=active.sum(),weak=neg.sum(),da=active.sum()-base['active'][:,9].sum(),
                     dw=neg.sum()-base['weak'][:,9].sum(),order=h.sig(arr))
            assert abs(row['delta']-row['map10']+high)<1.e-9
            counts=np.bincount(3*(first.astype('i4')+1)+value+1,minlength=9)
            row.update(dict(zip(['ww','wu','wa','uw','uu','ua','aw','au','aa'],counts)))
            assert row['da']==row['ua']+row['wa']-row['aw']-row['au']
            assert row['dw']==row['uw']+row['aw']-row['wa']-row['wu']
            if name.startswith('full_'):
                for comp in ('plain','without','swap'):
                    tx2=records[name.replace('full_',comp+'_')]
                    other=old.copy()
                    other[tx2[:,0],tx2[:,1]]=tx2[:,2]
                    other_metrics=curve(a,other)
                    v=paired((ap-other_metrics['ap'][:,9])[a.pos],a.groups[a.pos])
                    joint.append(dict(mode=m,policy=name,control=comp,delta=v['delta'],lo=v['lo'],hi=v['hi'],
                           active=row['active']-other_metrics['active'][:,9].sum(),
                           weak=row['weak']-other_metrics['weak'][:,9].sum(),
                           lists=(arr!=other).any(1).sum()))
            results.append(row)
        for objective in ['map10','da','dw']:
            pool=[r for r in results if r['mode']==m and not r['policy'].startswith(('swap_','without_'))]
            item=max(pool,key=lambda r:r[objective]*(-1 if objective=='dw'else 1))
            print(m,objective,item['policy'],item['moved'],item['map10'],item['da'],item['dw'],flush=True)
    rec={k:table(root,k,records)for k,records in [('decisions',results),('contrasts',joint)]}
    h.report(root/'verified.json',dict(locked=sha(root/'locked.json'),labels=h.BANK,grader=sha(__file__),
            tables=rec,production=False,reserved=False))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    review(ROOT/sys.argv[1])
