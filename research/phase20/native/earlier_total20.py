"""After sealing, count all active and weak reports under the original contract.

Only plain arrays are accepted as predictions. Fit, tuning and molecular
generation are impossible here. Secondary-view sensitivity uses identical
training, role assignments, and all 2,117 receptors.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,csv,json,os,re
import numpy as np

from contract20 import need,sha,check,durable
from carrier20 import c, destination
from carrier_live20 import COLUMNS
from carrier_eval20 import summary, compare, measures, discrimination
from earlier_inputs20 import fields, aliases, START, N, FOLDS

TARGETS = '836f047c7e3cf0d5dbbe71568733d9bc41b43995e60e1b57c8c04c7ebf92ae3f'
LATER = 'e047c16f9581d820153614e315b12bbfded411a2ec685dfc4e80e5c07ec58366'
REGISTRY = 'carrier_starters/3953a26792e2f1cc/343411.pbs-8'
PACK = '7a9b8039e450f7db710b9e010d8c7e532fba711a3be1de01faa26d5b07a08588'
PAIRS = [('assigned','permuted'), ('assigned','presence'), ('assigned','reports'),
         ('conditional_assigned','conditional_permuted'),
         ('mixture','shuffled_mixture'), ('mixture','assigned'),
         ('assigned','first_positive')]


def signed(target):
    paths=c.XX/'results/joint'/REGISTRY
    note=c.note(paths/'issued.json',LATER)
    need(not note['labels'] and not note['legacy'] and note['packet']==PACK,'Unexpected later receipt')
    data=c.read(c.pin(paths/'orders.npz',PACK))
    need(set(data)==set(COLUMNS)|{'q','eligible'},'Changed later archive')
    for k,x in data.items():
        need(c.sig(x)==note['keys'][k],'Changed later field '+k)
    c.eq(data['eligible'],target)
    expected=np.arange(START)
    c.eq(data['q'],expected[expected!=15874])
    return data


def earlier(name,pin):
    need(re.fullmatch(r'nEraIssue[A-Z]?/[a-f0-9]{16}/[0-9]+\.pbs-8',name),'Unknown forecast file')
    src=c.XX/'results/native'/name
    note=c.note(src/'summary.json',pin)
    need(note['labels']==0 and note['queries']==N and note['clock']=='earlier' and
         note['blocked']==14 and tuple(note['folds'])==FOLDS and len(note['checked'])==8 and
         note['repeated_scores']==N*2117*12*11,'Bad earlier receipt')
    q=fields()
    packages={}
    for key in ['direct','mirror','sign']:
        a=c.read(c.pin(src/(key+'.npz'),note['outputs'][key]))
        c.eq(a['eligible'],q['eligible'])
        c.eq(a['q'],q['q'])
        if key!='sign':
            need(set(a)==set(COLUMNS)|{'eligible','q'},'Different decision list')
        packages[key]=a
    return q,packages,note


def outcomes(q,late):
    ids=np.r_[late['q'],q['q']]
    mask=c.read(aliases(),'safe','eligible','fold')
    c.eq(np.flatnonzero(mask['safe']),ids)
    need(len(ids)==21841 and 15874 not in ids,'Alert included')
    columns=mask['eligible']
    c.eq(columns,q['eligible'])
    # First contact with development evaluation labels in this stage.
    path=Path(os.environ['BEN'])/'inputs/bank_dev.npz'
    bank=c.read(check(path,TARGETS),'q','bank','fold','groups','ok','pos','neg')
    c.eq(bank['q'],np.arange(21856))
    c.eq(bank['bank'],bank['q']>=START)
    c.eq(bank['fold'][ids],mask['fold'][ids])
    c.eq(bank['groups'][q['q']],q['groups'])
    c.eq(np.flatnonzero(bank['ok']),columns)
    group=bank['groups'][ids]
    need(not np.intersect1d(group[:-N],group[-N:]).size,'Clocks share a group')
    need(len(np.unique(np.stack([group,mask['fold'][ids]],1),axis=0))==len(np.unique(group)),
         'A study spans roles')
    y=np.zeros((21856,2637),'i1')
    for key,value in [('pos',1),('neg',-1)]:
        ix=bank[key]
        # Some recorded receptors are outside the nominated axis. They
        # remain measured cells in the AP denominator and are missed by
        # every order. The sign-only analysis has no scores for them.
        need(ix.dtype.kind in 'iu' and ix.ndim==1 and
             (ix>=0).all() and (ix<y.size).all() and
             not y.flat[ix].any(),'Invalid records')
        y.flat[ix]=value
        need(int((y==value).sum())==len(ix),'Duplicate records')
    c.log('Raw total',[(y>0).sum(),(y<0).sum(),(y>0).any(1).sum()])
    c.eq([(y>0).sum(),(y<0).sum(),(y>0).any(1).sum()],[23253,14172,18164])
    y=y[ids]
    n=(y>0).sum(1)
    w=(y<0).sum(1)
    need((n[-N:]>0).all() and int(np.count_nonzero(n))==18149,
         'Different full evaluation denominator')
    return dict(y=y,q=ids,g=group,n=n,w=w,fold=mask['fold'][ids])


def population(d,rows,eligible):
    return SimpleNamespace(**{k:v[rows]for k,v in d.items()},eligible=eligible)


def write(folder,name,lines):
    with (folder/(name+'.tsv')).open('x',encoding='utf8',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=list(lines[0]),delimiter='\t',lineterminator='\n')
        wr.writeheader()
        wr.writerows(lines)
    return sha(folder/(name+'.tsv'))


def run(name,pin):
    out=destination()
    q,early,proof=earlier(name,pin)
    late=signed(q['eligible'])
    data=outcomes(q,late)
    total=data['q']
    mask=total>=START
    allr={k:np.concatenate((late[k],early['direct'][k]))for k in COLUMNS}
    panels=dict(early=mask,late=~mask,pooled=np.ones(len(total),bool))
    ledger=[];paired=[];folds=[]
    cov={}
    for label,row in panels.items():
        x=population(data,row,q['eligible'])
        ranks={k:v[row]for k,v in allr.items()}
        tests=list(PAIRS)
        if label=='early':
            for key in COLUMNS:
                ranks['archive_input_'+key]=early['mirror'][key]
                tests.append((key,'archive_input_'+key))
            sign={k+'_sign':early['sign'][k] for k in ['assigned','permuted','presence','reports']}
            subset=x.y[:,x.eligible]
            known=SimpleNamespace(**vars(x))
            known.n=(subset>0).sum(1)
            known.w=(subset<0).sum(1)
            cov=discrimination(known,sign)
            cov['outside_nominated_axis']={'positive':int((x.n-known.n).sum()),
                                            'weak':int((x.w-known.w).sum()),
                                            'positive_rows_without_axis':int(((x.n>0)&(known.n==0)).sum())}
        val={k:measures(x,v)for k,v in ranks.items()}
        for key,m in val.items():
            ledger.append(dict(clock=label,method=key,**summary(x,m,np.ones(len(x.q),bool))))
            for fold in range(4):
                folds.append(dict(clock=label,method=key,role=fold,**summary(x,m,x.fold==fold)))
        for a,b in tests:
            result=compare(x,ranks[a],ranks[b],val[a],val[b])
            trans=result['old_new_weak_unmeasured_active']
            for metric,values in result['paired'].items():
                paired.append(dict(clock=label,method=a,reference=b,metric=metric,
                   lists=result['changed_lists'],first=result['changed_leader'],membership=result['changed_sets'],
                   affected_groups=result['affected_groups'],weak_to_active=trans[0][2],active_to_weak=trans[2][0],
                   unknown_to_active=trans[1][2],active_to_unknown=trans[2][1],**values))
    tables=dict(metrics=write(out,'metrics',ledger),paired=write(out,'paired',paired),
                folds=write(out,'folds',folds))
    offaxis={label:{'positive':int((data['y'][row][:,~np.isin(np.arange(2637),q['eligible'])]>0).sum()),
                   'weak':int((data['y'][row][:,~np.isin(np.arange(2637),q['eligible'])]<0).sum())} for label,row in panels.items()}
    result=dict(offaxis=offaxis,worker=sha(__file__),denominator='all active receptors per eligible positive query',
        intervals='paired difference in means, study-cluster sandwich t, exploratory',
        targets=TARGETS,later=LATER,earlier=pin,historical_omissions=True,
        independent_holdout=False,alerts=[14,1],queries=[3518,18323],conditional_earlier=cov,
        roles=proof['folds'],tables=tables,models_fitted_here=0)
    durable(out/'summary.json',result)
    c.log('PASS',sha(out/'summary.json'),tables)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('issued')
    p.add_argument('pin')
    a=p.parse_args()
    run(a.issued,a.pin)

