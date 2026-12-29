"""Outcome use begins after the signed candidate-wise comparison is complete."""
import gate20 as plan
from gate20 import prior,np,json,Path,os,sys
import csv
def load(job):
    folder=plan.ROOT/job
    seal=folder/'sealed.json'
    info=json.loads(seal.read_text())
    assert info['scripts']==plan.code() and not info['labels'] and not info['fit']
    assert len(info['arms'])==23 and len(info['sources'])==8
    collect={k:[]for k in ['ids',*info['arms']]};target=None
    for clock in ('late','early'):
        for k in range(4):
            key=clock+str(k);control=info['sources'][key]
            with np.load(prior.verify(folder/(key+'.npz'),control['forecast']),allow_pickle=False)as f:
                if target is None:target=f['axis']
                np.testing.assert_array_equal(f['axis'],target)
                for m in collect:collect[m].append(f[m])
    items={k:np.concatenate(v)for k,v in collect.items()}
    ix=np.argsort(items['ids'])
    values={k:v[ix]for k,v in items.items()}
    for key in info['arms']:
        v=values[key]
        assert v.shape==(21841,10)and np.isin(v,target).all()and (np.diff(np.sort(v,1),axis=1)>0).all()
    return values,target,info,prior.sha(seal)

def main(job):
    values,axis,stamp,proof=load(job)
    raw,baseline,_,_=prior.reopen()
    np.testing.assert_array_equal(raw['q'],values.pop('ids'))
    np.testing.assert_array_equal(raw['axis'],axis)
    q=np.arange(len(raw['q']))
    for k,v in baseline.items():
        np.testing.assert_array_equal(v[q[:,None],values[k]],np.arange(1,11)[None].repeat(len(q),0))
    print('REFERENCE CONTROLS',len(q)*10*len(baseline),flush=True)
    ledger=[];pairs=[]
    y=raw['y'];ok=raw['n']>0
    gold=values['protein'];labels=y[q[:,None],gold]
    stats={}
    for k,v in values.items():
        status=y[q[:,None],v];a=status>0;w=status<0
        ap=(a*a.cumsum(1)/np.arange(1,11)).sum(1)/np.maximum(1,raw['n'])
        stats[k]=dict(map10=ap,hit1=a[:,0].astype(int),active10=a.sum(1),weak1=w[:,0].astype(int),
                      weak10=w.sum(1),recall=a.sum(1)/np.maximum(1,raw['n']))
    late=q<18323
    for clock,mask in [('pooled',q>=0),('late',late),('early',~late),
                      ('one',raw['n']==1),('multiple',raw['n']>1),('no_active',raw['n']==0)]:
        pos=mask&ok
        for k,v in values.items():
            status=y[q[:,None],v];a=status>0;w=status<0
            ms=stats[k]
            same=gold[mask,:,None]==v[mask,None,:]
            gone=~same.any(2);added=~same.any(1)
            ledger.append(dict(clock=clock,method=k,queries=int(mask.sum()),positive=int(pos.sum()),
                    map10=ms['map10'][pos].mean()if pos.any()else '',hit1=a[pos,0].mean()if pos.any()else '',
                    recall=ms['recall'][pos].mean()if pos.any()else '',active1=a[mask,0].sum(),weak1=w[mask,0].sum(),
                    active10=a[mask].sum(),weak10=w[mask].sum(),
                    gained_active=(a[mask]&added).sum(),lost_active=((labels[mask]>0)&gone).sum(),
                    gained_weak=(w[mask]&added).sum(),lost_weak=((labels[mask]<0)&gone).sum(),
                    sets=gone.any(1).sum(),first=(gold[mask,0]!=v[mask,0]).sum()))
            if clock not in ('pooled','late','early'):continue
            refs=['protein','direct']
            if k in ('local','guarded','free','prior','strongest','local_vote','corroborated'):
                refs+=['local','local_null','no_gate','half','rotated','scrambled','wrong_sign']
            for ref in refs:
                if ref==k:continue
                for metric,num in ms.items():
                    take=pos if metric in ('map10','hit1','recall')else mask
                    diff=num[take]-stats[ref][metric][take]
                    n,lo,hi,worst,best=prior.ci(diff,raw['g'][take])
                    pairs.append(dict(clock=clock,method=k,base=ref,metric=metric,units=int(take.sum()),
                                groups=n,delta=diff.mean(),low=lo,high=hi,leave_one_min=worst,leave_one_max=best))
    home=prior.HOME/'results/biology/gate_a'/'report'
    home.mkdir(parents=True,exist_ok=False)
    for key,lines in [('ledger',ledger),('paired',pairs)]:
        with (home/(key+'.tsv')).open('x',newline='')as f:
            wr=csv.DictWriter(f,fieldnames=list(lines[0]),delimiter='\t',lineterminator='\n')
            wr.writeheader();wr.writerows(lines)
    card=dict(prior=prior.PROOF,scripts=stamp['scripts'],reader=prior.sha(Path(__file__)),
         signals=proof,release=job,rank_matches=len(q)*10*len(baseline),
         study_checks=stamp['singleton_and_reversed'],entries=sum(v['opportunities']for v in stamp['sources'].values()))
    (home/'audit.json').write_text(json.dumps(card,indent=2,sort_keys=True)+'\n')
    (home/'signed.json').write_text(json.dumps({p.name:prior.sha(p)for p in home.iterdir()},sort_keys=True))
    for row in ledger:
        if row['clock']=='pooled':print(row['method'],round(row['map10'],7),row['active10'],row['weak10'])
    print('VERIFIED',prior.sha(home/'signed.json'),flush=True)
if __name__=='__main__':main(sys.argv[1])
