"""Score the complete sealed list of conditional substitution policies."""
import csv,sys,os,json
import kernel_selection20 as plan
from contrast20 import prior,np,Path

def report(job):
    base=plan.ROOT/job
    seal=base/'sealed.json'
    doc=json.loads(seal.read_bytes())
    assert doc['sources']==plan.code()and not doc['labels'] and not doc['refit']
    assert doc['archives']==[plan.SOURCE,*plan.PINS]and len(doc['records'])==8
    assert len(doc['arms'])==18
    values={}
    for mode in ('independent','joint'):
        collect={k:[] for k in ['ids',*doc['arms']]}
        for i in range(4):
            key=mode+str(i)
            f=prior.verify(base/(key+'.npz'),doc['records'][key]['output'])
            with np.load(f)as x:
                if not i and mode=='independent':axis=x['axis']
                np.testing.assert_array_equal(x['axis'],axis)
                for k in collect:collect[k].append(x[k])
        order=np.argsort(np.concatenate(collect['ids']))
        values[mode]={k:np.concatenate(z)[order]for k,z in collect.items()}
    raw,_,_,_=prior.reopen()
    q=np.arange(18323)
    np.testing.assert_array_equal(axis,raw['axis'])
    g=raw['g'][q];n=raw['n'][q];y=raw['y'][q];pos=n>0
    weak=(y<0).sum(1);mix=pos&(weak>0)
    assert pos.sum()==14631
    results=[];effects=[]
    for mode,z in values.items():
        np.testing.assert_array_equal(z.pop('ids'),raw['q'][q])
        old=z['base'];labels=y[q[:,None],old]
        metrics={}
        for key,order in z.items():
            observed=y[q[:,None],order];a=observed>0;w=observed<0
            assert order.shape==(18323,10)and np.isin(order,axis).all()
            below=(a*(weak[:,None]-np.cumsum(w,axis=1))).sum(1)
            tie=(n-a.sum(1))*(weak-w.sum(1))
            m=metrics[key]=dict(map10=(a*a.cumsum(1)/np.arange(1,11)).sum(1)/np.maximum(n,1),
                    active1=a[:,0]*1,weak1=w[:,0]*1,recall=a.sum(1)/np.maximum(n,1),active10=a.sum(1),
                    weak10=w.sum(1),preference=(below+.5*tie)/np.maximum(n*weak,1))
            same=old[:,:,None]==order[:,None,:];gone=~same.any(2);added=~same.any(1)
            row=dict(mode=mode,method=key,n=len(n),positive=pos.sum(),mixed=mix.sum(),
                map10=m['map10'][pos].mean(),hit1=a[pos,0].mean(),recall=m['recall'][pos].mean(),
                preference=m['preference'][mix].mean(),active1=a[:,0].sum(),weak1=w[:,0].sum(),
                active10=a.sum(),weak10=w.sum(),gained_active=(a&added).sum(),lost_active=((labels>0)&gone).sum(),
                gained_weak=(w&added).sum(),lost_weak=((labels<0)&gone).sum(),changed=gone.any(1).sum(),
                first_changes=(old[:,0]!=order[:,0]).sum())
            assert ((row['active10']-(labels>0).sum())==row['gained_active']-row['lost_active'] and
                    (row['weak10']-(labels<0).sum())==row['gained_weak']-row['lost_weak'])
            if key=='base':
                expected=.67195114 if mode=='independent'else row['map10']
                if mode=='joint':assert .55<expected<.9
                assert abs(row['map10']-expected)<8e-7,(mode,expected,row['map10'])
            results.append(row)
            print(mode,key,round(row['map10'],7),row['active10'],row['weak10'],round(row['preference'],6),flush=True)
        for key,series in metrics.items():
            for ref in ['base','marginal','paired','reverse']:
                if key==ref:continue
                for metric,v in series.items():
                    mask=pos if metric in ('map10','recall')else mix if metric=='preference'else q>=0
                    d=v[mask]-metrics[ref][metric][mask]
                    k,lo,hi,worst,best=prior.ci(d,g[mask])
                    effects.append(dict(mode=mode,method=key,reference=ref,metric=metric,n=len(d),groups=k,
                            delta=d.mean(),low=lo,high=hi,leave_one_min=worst,leave_one_max=best))
    folder=plan.ROOT/'report'
    folder.mkdir(exist_ok=False)
    for key,rows in [('results',results),('effects',effects)]:
        with (folder/(key+'.tsv')).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
            writer.writeheader();writer.writerows(rows)
    (folder/'audit.json').write_text(json.dumps(dict(input=prior.sha(seal),job=job,
        protocol=doc['sources'],source=prior.sha(Path(__file__)),reader=prior.PROOF),sort_keys=True,indent=1)+'\n')
    (folder/'signed.json').write_text(json.dumps({p.name:prior.sha(p) for p in folder.iterdir()},sort_keys=True))
    print('VERIFIED',prior.sha(folder/'signed.json'),flush=True)
if __name__=='__main__':report(sys.argv[1])
