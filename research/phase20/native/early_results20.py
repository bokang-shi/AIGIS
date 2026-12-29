"""Compare sealed independent raw estimates across the two distinct banks."""
from pathlib import Path
import sys,json,csv,os,re
import numpy as np
from contract20 import sha,check,need,durable
import posterior_scores20 as previous
import early_issue20 as model
import early_posterior20 as api

LATE='nSoloDirect/2de787c116a08603/345477.pbs-8'
LATE_DIGEST='8d6d9d2e1ea89feb7dac472678b42c436e09307f1a0038c0835cc67860e84eb9'
CHECK='nSoloRead/cac96bbbeba09e48/345495.pbs-8'
CHECK_DIGEST='b97eacb8b3a12caec049450b02b15dfffe410200044454d737971a8282a7026d'
PAIRS=(('protein','direct'),('protein','scrambled'),('protein','assigned'),
       ('protein','panel'),('protein','mixture'),('direct','assigned'),('direct','reverse'),
       ('direct','independent'),('direct','moved'),('consensus','relocated'),
       ('consensus','signed_null'),('consensus','direct'),('consensus','protein'),
       ('product','exposure'),('product','consensus'),('product','protein'),
       ('biology','shuffled'),('biology','separate'),('biology','permuted_biology'),
       ('biology','assigned'),('biology','protein'))


def roster(root,stage,digest):
    need(re.fullmatch(r'nEarlyIssue[A-Z]?/[0-9a-f]{16}/[0-9]+\.pbs-8',stage),'Unrecognized predictions')
    path=root/stage
    d=json.loads(check(path/'summary.json',digest).read_text())
    need(d['approval']=='earlier' and d['fresh_strings']and d['models']==model.WEIGHTS and
         d['bank']==model.core.REGISTERED and d['program']==sha(model.__file__)and
         d['engine']==sha(model.core.__file__) and d['service']==sha(api.__file__)
         and d['labels']==0 and d['rows']==3518 and d['alerts']==14 and d['targets']==2117 and
         d['reference']==model.OLDPIN and d['columns']==list(api.COLUMNS)and
         d['posterior']==list(api.ORDER),'Unmatched signed early forecast')
    u=json.loads(check(path/'ungraded.json',d['sealed']).read_text())
    operation=json.loads(check(path/'checks.json',d['tests']).read_text())
    need(operation['blocked']and operation['model']=='mean' and u==d['blocks']and
         operation['checks']['single']['ranks']==10*len(api.COLUMNS),'Deployment checks absent')
    raw=json.loads(check(root/model.OLDER/'summary.json',model.OLDPIN).read_text())
    ids=[];fold=[];outputs={k:[]for k in api.COLUMNS};targets=None
    for k,n in enumerate(model.ROLE):
        z=u[str(k)]
        old=raw['blocks'][str(k)]
        need(z['role']==k and z['n']==n,'Wrong omission')
        for key in ('q','fp','clear','fold','eligible'):
            need(z['columns'][key]==old['columns'][key],'Mismatch to previous release')
        with np.load(check(path/(str(k)+'.npz'),z['packet']),allow_pickle=False)as f:
            if targets is None:targets=f['eligible']
            np.testing.assert_array_equal(targets,f['eligible'])
            ids.append(f['q'])
            fold.append(f['fold'])
            need(np.all(f['fold']==k) and f['clear'].all()and len(f['q'])==n,
                 'Incorrect role or identity')
            for name,lists in outputs.items():
                a=f[name]
                need(a.shape==(n,10)and np.isin(a,targets).all()and
                     (np.diff(np.sort(a,axis=1),axis=1)>0).all(),'Bad nomination')
                lists.append(a)
    idx=np.argsort(np.concatenate(ids))
    return targets,np.concatenate(ids)[idx],np.concatenate(fold)[idx],{
           name:np.concatenate(z,axis=0)[idx]for name,z in outputs.items()}


def evaluate(stage,digest):
    home=Path(os.environ['XX'])
    root=home/'results/native'
    targets,q,roles,orders=roster(root,stage,digest)
    old=json.loads(check(root/CHECK/'summary.json',CHECK_DIGEST).read_text())
    need(old['raw']==LATE_DIGEST and old['worker']==sha(previous.__file__),'Wrong previous comparison')
    # First encounter with the evaluation outcomes. No trained component runs here.
    observed,scorer,base,modes,info,source=previous.forecasts(home,LATE,LATE_DIGEST)
    n=len(modes['protein'])
    scorer.c.eq(targets,base['early']['eligible'])
    scorer.c.eq(q,base['early']['q'])
    scorer.c.eq(roles,observed['fold'][n:])
    need(n==18323 and len(roles)==3518 and len(observed['q'])==21841,'Wrong complete denominator')
    bins={'early':np.arange(n,n+len(q)),'pooled':np.arange(n+len(q))}
    ledger=[];paired=[];folds=[]
    baseline={name:base['early'][name]for name in ('assigned','permuted','mixture','shuffled_mixture')}
    for label,ix in bins.items():
        pop=scorer.population(observed,ix,targets)
        joint={k:np.concatenate((modes['protein'],v))[ix] for k,v in {**baseline,**orders}.items()}
        pairs=list(PAIRS)
        if label=='pooled':
            # Matched both-clock mechanisms and reassignment controls.
            for name in ('direct','scrambled','panel','consensus','relocated','biology','shuffled','separate'):
                joint['both_'+name]=np.concatenate([modes[name],orders[name]])
            joint['both_assigned']=np.concatenate([base['late']['assigned'],baseline['assigned']])
            pairs.extend([('protein','both_direct'),('protein','both_scrambled'),
                          ('protein','both_assigned'),('both_consensus','both_relocated'),
                          ('both_biology','both_shuffled'),('both_biology','both_separate')])
        values={name:scorer.measures(pop,x)for name,x in joint.items()}
        for name,z in values.items():
            ledger.append(dict(clock=label,method=name,**scorer.summary(pop,z,np.ones(len(ix),bool))))
            for k in range(4):
                folds.append(dict(clock=label,role=k,method=name,**scorer.summary(pop,z,pop.fold==k)))
        for method,ref in pairs:
            contrast=scorer.compare(pop,joint[method],joint[ref],values[method],values[ref])
            t=contrast['old_new_weak_unmeasured_active']
            for metric,interval in contrast['paired'].items():
                paired.append(dict(clock=label,method=method,reference=ref,metric=metric,
                 lists=contrast['changed_lists'],first=contrast['changed_leader'],membership=contrast['changed_sets'],
                 affected_groups=contrast['affected_groups'],weak_to_active=t[0][2],active_to_weak=t[2][0],
                 unknown_to_active=t[1][2],active_to_unknown=t[2][1],**interval))
    ref=check(root/CHECK/'metrics.tsv',old['tables']['metrics'])
    early={(r['clock'],r['method']):r for r in csv.DictReader(source.open(),delimiter='\t')}
    previous_rows={(r['clock'],r['method']):r for r in csv.DictReader(ref.open(),delimiter='\t')}
    checks=0
    for row in ledger:
        name=row['method']
        before=None
        if row['clock']=='early'and name in baseline:before=early['early',name]
        elif row['clock']=='pooled' and name in ('assigned','mixture','both_assigned'):
            prior={'assigned':'protein','mixture':'protein_earlier_mix','both_assigned':'assigned'}
            before=previous_rows['pooled',prior[name]]
        if before:
            need(all(str(v)==before[k]for k,v in row.items()if k!='method'),'Existing score moved')
            checks+=1
    need(checks==7,'Missing prior references')
    out=scorer.destination()
    tables={key:scorer.write(out,key,rows)for key,rows in [('metrics',ledger),('folds',folds),('paired',paired)]}
    durable(out/'summary.json',dict(early=digest,late=LATE_DIGEST,checks=checks,prior=CHECK_DIGEST,
        script=sha(__file__),labels='development only',tuned_here=False,roles=4,first='protein',
        fixed_later='protein',n=21841,positive_n=18149,alerts=[14,1],model=model.WEIGHTS,tables=tables))
    print('Earlier posterior report',sha(out/'summary.json'),flush=True)


if __name__=='__main__':
    evaluate(*sys.argv[1:])
