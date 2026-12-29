"""Joint distance and donor strata, with target concentration diagnostics."""
from pathlib import Path
import csv
import numpy as np
from threadpoolctl import threadpool_limits
import chemical_distance20 as prior
from chemical_distance20 import io,sha,sig,demand

LOCATION='nAxisDists/8742156d4d453b58/346444.pbs-8'
STAMP='92602fd12beffe4708afe889cdad235d66fa9fa7852013220ff489cde63dcc0d'


def cell(r,u,v,active,after,before,diff,g,pos,ci):
    # Recover every observed pair's actual contribution, even where it was missed.
    result=dict()
    for key,truth in [('active',active),('weak',~active)]:
        j=r&truth
        result[key]=int(j.sum())
        a=after[j]
        b=before[j]
        result[key+'_targets']=int(np.unique(v[j]).size)
        for p,depth in [('first',1),('ten',10)]:
            hit=(a>0)&(a<=depth)
            old=(b>0)&(b<=depth)
            z=hit.astype('i4')-old.astype('i4')
            c=np.bincount(v[j],weights=z,minlength=2637)
            lead=f'{key}_{p}_'
            result.update({lead+'net':int(z.sum()),lead+'after':int(hit.sum()),
              lead+'before':int(old.sum()),lead+'lowest_without_target':int(c.sum()-c.max()),
              lead+'highest_without_target':int(c.sum()-c.min()),lead+'positive_targets':int(np.sum(c>0)),
              lead+'negative_targets':int(np.sum(c<0))})
    delta=np.bincount(u[r],weights=diff[r],minlength=len(g))[pos]
    k,lo,hi,_,_=ci(delta,g[pos])
    result.update(groups=int(k),mean=float(delta.mean()),low=lo,high=hi)
    return result


def run():
    folder=io.directory(io.HOME/io.token())
    previous=io.note(io.HOME/LOCATION/'summary.json',STAMP)
    demand(previous['script']==sha(prior.__file__),'Changed reference')
    q,fold,axis,comparisons,ref=prior.bind()
    history=prior.historical()
    d,_,_,_=history.reopen()
    rows,n=history.identify(d)
    demand(n==160 and sig(rows)==previous['computed'],'Different pairs or occupancies')
    count=len(q)
    for x,y in [(q,d['q'][:count]),(axis,d['axis']),(fold,d['fold'][:count])]:
        np.testing.assert_array_equal(x,y)
    u,t,h,x,y=rows[rows[:,0]<count].T
    demand((h>0).all()and np.isin(t,axis).all(),'Missing active history')
    dist=x*10<y*3
    bins=np.select([h<20,h<100,h<500],['1-19','20-99','100-499'],'500+')
    positives=d['n'][:count]>0
    true=d['y'][u,t]>0
    output=[]
    for a,b,j,k in comparisons:
        for group in ('full','common'):
            p,pa=prior.measures(d,u,t,j[group])
            v,pb=prior.measures(d,u,t,k[group])
            for zone,mask in [('far',dist),('closer',~dist)]:
                for name in sorted(np.unique(bins)):
                    data=cell(mask&(bins==name),u,t,true,p,v,pa-pb,d['g'][:count],positives,history.ci)
                    output.append(dict(method=a,reference=b,case=group,zone=zone,support=name,**data))
    out=folder/'cross.tsv'
    with out.open('x',newline='') as fd:
        wr=csv.DictWriter(fd,fieldnames=list(output[0]),delimiter='\t',lineterminator='\n')
        wr.writeheader()
        wr.writerows(output)
    status=dict(source=STAMP,history=previous['computed'],script=sha(__file__),table=sha(out),rows=len(output),
                queries=count,events=len(u),positives=int(positives.sum()),training=False)
    print('Support crossing',io.save(folder/'summary.json',status),flush=True)


if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run()
