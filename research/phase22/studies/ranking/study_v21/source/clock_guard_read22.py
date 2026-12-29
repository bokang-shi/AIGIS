"""Closed, development-only evaluation of regularized signed interventions."""
from clock_guard22 import *
from readout import Audit,paired
import gzip,csv
PIN='f334ab35fc13ef46259936cf835e5c1c151cffea986f226a25b1339495168eff'

def bootstrap(h,q,scores,comparisons):
    labels,i=np.unique(h.groups[q],return_inverse=True)
    i=i.ravel();n=len(labels)
    keys=[];total=[];counts=[]
    masks=dict(map10=h.pos[q],choice=h.mix[q],a10=np.ones(len(q),bool),w10=np.ones(len(q),bool))
    for start,end in comparisons:
        for key,valid in masks.items():
            keys.append((start,end,key))
            effect=scores[end][key]-scores[start][key]
            total.append(np.bincount(i,weights=effect*valid,minlength=n))
            counts.append(np.bincount(i,weights=valid,minlength=n))
    matrix=np.column_stack(total+counts).astype('f8')
    sample=[];rng=np.random.default_rng(74938)
    for _ in range(64):
        index=rng.integers(n,size=(64,n))+np.arange(64)[:,None]*n
        group=np.bincount(index.ravel(),minlength=n*64).reshape(64,n)
        s,t=np.split(group@matrix,2,axis=1)
        assert (t>0).all()
        sample.append(s/t)
    limits=np.quantile(np.vstack(sample),[.025,.975],axis=0)
    return {key:limits[:,j]for j,key in enumerate(keys)}
def main():
    stamp=file(check(TARGET/'forecasts.json',PIN))
    assert not stamp['assay_input']
    check(HERE/'clock_guard22.py',stamp['source'])
    h=Audit();q=np.flatnonzero(h.roster['safe'])
    groups=h.groups[q];valid=h.pos[q]
    modes=dict(all=valid,nonkey=valid&~np.isin(groups,[2,7,27,78]),
         low=valid&(h.sim[q]<.5),near=valid&(h.sim[q]>=.6),mixed=h.mix[q],many=h.yes[q]>1)
    summaries=[];effects=[];compact=[]
    for tag,r in stamp['issued'].items():
        forecasts=read(check(TARGET/(tag+'.npz'),r['packet']))
        assert sig(q)==r['identity']and sig(h.roster['eligible'])==r['eligible']
        reports=gzip.decompress((SCOPE/(tag+'.json.gz')).read_bytes())
        verified=json.loads(reports)
        assert verified['study']==r['earlier']
        points={};obs={}
        for key,x in forecasts.items():
            assert sig(x)==r['orders'][key]
            y=h.flags(x,q)
            metrics=h.summary(y,q)
            if key in ('message','far','product','safeguard'):
                origin=verified['metrics']['table'][key if key in ('message','far')else 'union_'+key+'_opened']
                assert abs(origin['map10']-metrics['map10'])<1.e-10
                assert all(origin[k]==metrics[k]for k in ('a1','w1','a3','w3','a10','w10'))
            summaries.append(dict(condition=tag,method=key,**metrics,receipt=r['orders'][key]))
            points[key]=y;obs[key]=metrics
        tests=[(k,b)for k in ['message','product','safeguard']for b in forecasts if k!=b]
        results=bootstrap(h,q,points,tests)
        for a,b in tests:
            for metric in ('map10','choice','a10','w10'):
                ok=valid if metric=='map10'else h.mix[q]if metric=='choice'else np.ones(len(q),bool)
                delta=points[b][metric]-points[a][metric]
                before,after=obs[a][metric],obs[b][metric]
                numeric=paired(delta[ok],groups[ok])
                exclusion=[delta[ok&(h.fold[q]!=role)].mean()for role in range(4)]
                lo,hi=results[a,b,metric]
                effects.append(dict(condition=tag,from_policy=a,to_policy=b,metric=metric,
                 before=before,after=after,net=after-before,boot_low=lo,boot_high=hi,
                 **{k:numeric[k]for k in ('n','groups','delta','lo','hi','equalgroup','minusbest','minusthree')},
                 omission_min=min(exclusion),omission_max=max(exclusion)))
            for label,keep in modes.items():
                effect=(points[b]['map10']-points[a]['map10'])[keep]
                sub=paired(effect,groups[keep])
                compact.append(dict(condition=tag,from_policy=a,to_policy=b,stratum=label,
                      **{k:sub[k]for k in ('n','groups','delta','lo','hi','equalgroup','minusbest','minusthree')}))
    bound={}
    for k,collection in [('summary',summaries),('effects',effects),('strata',compact)]:
        f=TARGET/(k+'.tsv')
        with f.open('x',encoding='utf8',newline='')as handle:
            writer=csv.DictWriter(handle,fieldnames=collection[0],delimiter='\t',lineterminator='\n')
            writer.writeheader();writer.writerows(collection)
        bound[k]=dict(rows=len(collection),hash=sha(f))
    p=TARGET/'index.json'
    report(p,dict(sealed=PIN,code=sha(Path(__file__)),registered=stamp['source'],evaluation=BANK,
        q=sig(q),outputs=bound,primary='saturation',eligible=18323,positive=14631,mixed=6119,
        bootstrap='4096 paired chemical resamples at fixed library membership, leave-one-library-out sensitivity',
        rates='AP and choice on positive and mixed. Active and weak reported counts, grouped effects per all query.',
        warning='Previously explored open data. Additional interventions are exploratory.'))
    log('signed',sha(p))
if __name__=='__main__':main()
