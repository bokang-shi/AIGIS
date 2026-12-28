"""Read signed predictions on both clocks. No fits or current issuance here."""
from pathlib import Path
import os,sys,csv,re
import numpy as np
import tail_io20 as io
import tail_live20 as live
from tail_score20 import sha,sig,demand

PREVIOUS='49416b2769f896ff940b1721ef792c00fe795a95ced86fa5277cfc2cfc4fe76f'
EARLY='nEarlyIssue/59ef4ffae8032a35/345650.pbs-8'
EARLY_SIGN='48c10d95e5479cd449c9ddcd20ab13b50562cfd1557ca7cdc543624a19300529'
OLD_READ='nEarlyRead/49416b2769f896ff/345684.pbs-8'
PRIOR='b32de55e807b00669c1bffd6f344e847ff738b653cb72e8d757f0bb5d21e2a5f'
PAIRS=tuple((key,'protein')for key in live.ORDERS if key!='protein')+(
     ('rarity','competition'),('rarity','rotated'),('competition','single'),
     ('rarity','single'),('rarity','active'),('active','product'),('product','exposure'))


def import_prior():
    path=io.ROOT/'releases'/PREVIOUS[:16]
    inventory=path/'SHA256SUMS'
    demand(sha(inventory)==PREVIOUS,'Missing scoring software')
    for line in inventory.read_text().splitlines():
        digest,file=line.split('  ',1)
        source=(path/file).resolve(strict=True)
        demand(source.is_relative_to(path.resolve()) and sha(source)==digest,'Changed scorer')
    sys.path.insert(0,str(path/'native'))
    import early_results20 as e
    demand(Path(e.__file__).resolve().parent==(path/'native').resolve(),'Prior code changed')
    return e


def verify(name,stamp):
    demand(re.fullmatch(r'nTailIssue[A-Z]?/[0-9a-f]{16}/[0-9]+\.pbs-8',name),'Unexpected origin')
    src=io.HOME/name
    summary=io.note(src/'summary.json',stamp)
    issue=io.note(src/'issued.json',summary['seal'])
    demand(not issue['legacy'] and not issue['known_candidates'] and not issue['peer']
      and not issue['measurements']and issue['methods']==list(live.ORDERS)and
      issue['endpoint']==sha(live.__file__)and issue['molecular']==io.PIN and
      summary['compared']==183230 and all(summary[k]==v for k,v in issue.items()),'Issue mismatch')
    data=src/'orders.npz'
    demand(sha(data)==issue['packet'],'Changed packet')
    with np.load(data,allow_pickle=False)as z:
        q=z['q']
        fold=z['fold']
        eligible=z['eligible']
        answers={k:z[k]for k in live.ORDERS}
        nominees=z['candidates']
    demand(len(q)==18323 and np.unique(q).size==18323 and 15874 not in q and
           (np.diff(q)>0).all()and nominees.shape==(len(q),96) and
           np.isin(nominees,eligible).all()and np.all(np.diff(np.sort(nominees),axis=1)>0),
           'Unrecognised axes')
    for k in range(4):
        previous=issue['role'][str(k)]
        ix=fold==k
        demand(previous['omission']==k and previous['queries']==ix.sum()and
               previous['calibration']==(~ix).sum()and sig(q[ix])==previous['q']
               and sig(eligible)==previous['axis']and sig(nominees[ix])==previous['candidates'],
               'Fold rotation mismatch')
        for mode in answers:
            demand(previous['order'][mode]==sig(answers[mode][ix]),'Reordered output')
    return q,fold,eligible,answers,nominees,issue


def coverage(pop,nominees):
    # Oracle only, never supplied to a learner or used to rerank.
    cells=np.take_along_axis(pop.y,nominees,axis=1)
    hits=(cells>0).sum(1)
    val=np.minimum(10,hits)/np.maximum(1,pop.n)
    result=[]
    for key,ix in [('all',np.ones(len(hits),bool))]+[(str(k),pop.fold==k) for k in range(4)]:
        good=ix&(pop.n>0)
        result.append(dict(role=key,queries=int(ix.sum()),positive_n=int(good.sum()),
            active=int(pop.n[ix].sum()),weak=int(pop.w[ix].sum()),
            offered_active=int((cells[ix]>0).sum()),offered_weak=int((cells[ix]<0).sum()),
            recovered_rows=int((hits[ix]>0).sum()),upper_ap=float(val[good].mean()),
            upper_hit=float((hits[good]>0).mean())))
    return result


def read(stage,digest):
    q,fold,eligible,answers,nominees,info=verify(stage,digest)
    e=import_prior()
    old=io.note(io.HOME/OLD_READ/'summary.json',PRIOR)
    demand(old['early']==EARLY_SIGN and old['late']==io.PIN,'Different comparator')
    axis,early,roles,first=e.roster(io.HOME,EARLY,EARLY_SIGN)
    # Previous raw read process opens development measurements after all predictions are fixed.
    observed,scorer,base,late,card,source=e.previous.forecasts(io.ROOT,e.LATE,e.LATE_DIGEST)
    n=len(q)
    for a,b in ((q,observed['q'][:n]),(early,observed['q'][n:]),(roles,observed['fold'][n:]),
                (axis,eligible),(fold,observed['fold'][:n]),(late['protein'],answers['protein'])):
        np.testing.assert_array_equal(a,b)
    out=scorer.destination()
    ledger=[];roles=[];paired=[];slices=[]
    for clock,L in [('late',n),('pooled',n+len(early))]:
        pop=scorer.population(observed,np.arange(L),axis)
        if clock=='late':pool=coverage(pop,nominees)
        methods={k:np.concatenate((v,first['protein']))[:L]for k,v in answers.items()}
        values={name:scorer.measures(pop,x)for name,x in methods.items()}
        for name,z in values.items():
            ledger.append(dict(clock=clock,method=name,**scorer.summary(pop,z,np.ones(L,bool))))
            for k in range(4):
                roles.append(dict(clock=clock,role=k,method=name,**scorer.summary(pop,z,pop.fold==k)))
            for bucket,ix in [('single',pop.n==1),('multiple',pop.n>1),
                   ('weak_only',(pop.w>0)&(pop.n==0)),('mixed',(pop.w>0)&(pop.n>0))]:
                slices.append(dict(clock=clock,subset=bucket,method=name,**scorer.summary(pop,z,ix)))
        for method,ref in PAIRS:
            test=scorer.compare(pop,methods[method],methods[ref],values[method],values[ref])
            t=test['old_new_weak_unmeasured_active']
            for metric,interval in test['paired'].items():
                paired.append(dict(clock=clock,method=method,reference=ref,metric=metric,
                  lists=test['changed_lists'],first=test['changed_leader'],membership=test['changed_sets'],
                  affected_groups=test['affected_groups'],weak_to_active=t[0][2],active_to_weak=t[2][0],
                  unknown_to_active=t[1][2],active_to_unknown=t[2][1],**interval))
    previous=io.HOME/OLD_READ/'metrics.tsv'
    demand(sha(previous)==old['tables']['metrics'],'Unknown baseline')
    with previous.open()as fd:
        check=next(r for r in csv.DictReader(fd,delimiter='\t')if
                   r['clock']=='pooled'and r['method']=='protein')
        now=next(r for r in ledger if r['clock']=='pooled'and r['method']=='protein')
        demand(all(str(v)==check[k]for k,v in now.items()),'Unmatched previous control')
    tables={name:scorer.write(out,name,rows)for name,rows in
            [('metrics',ledger),('paired',paired),('folds',roles),('coverage',pool),('subsets',slices)]}
    summary=dict(script=sha(__file__),inputs=digest,fit=info['summary_training'],weights=info['weights'],
       packet=info['packet'],training='doubly group excluded molecular predictions',
       earlier=EARLY_SIGN,baseline=PRIOR,counts=[18323,3518],alerts=[1,14],tuning=False,
       prior_software=PREVIOUS,tables=tables,methods=live.ORDERS)
    print('Assessment',io.save(out/'summary.json',summary),flush=True)


if __name__=='__main__':read(*sys.argv[1:])

