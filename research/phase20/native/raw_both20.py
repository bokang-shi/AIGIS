"""Score already sealed Independent predictions from eight raw role calls.

Only aggregate summaries are written. No imputation, renormalisation, model
inference or policy selection occurs in this process. The historical digest
comparison is separate from scoring the actual issued rankings.
"""
from pathlib import Path
import argparse
import json
import sys
import os
import re
import numpy as np
from contract20 import check,sha,durable,need

EARLY='nRawEarly/ee62523cc500a6ee/344667.pbs-8'
LATE='raw_clean/0bc87b42a3b8a94a/344655.pbs-8'
SOURCE='fa0ea67a45b4f856'
PROGRAM='975c483a74ef7b036182bb2a4958897f8d9251847b1a52a10b04005394c58bd0'
MODULES=['dfc1f7bda59f6ec084eb95e116cef6ed9fb4cbc4b5b92c8ca3255489a9c40d95',
         'b43c01395c0644cb6aeb177353871250cf3a3e19f15b5ea817e5e149f9542cdd']
WORDS='e296372a90ddca031797eb800895bd14387d4ecf704e1969ae6e0bfe6f440157'
PRIOR='474a5fb1ad5b0ca79a43e068ec5a3aaeb94d4f709a4158d62caa3490e5e52c2c'
PAST='nEraIssueD/e3abb731e0a04ef9/344064.pbs-8'
PACK='9b855732368c27a7ad745877d6604c98841f73746ab18785aeb8cd5bed2426d7'
LATE_SOURCE='2089cc03377a76551704916a6271c12f7c2c6f2ba0bd144f6cec8c836ba3e525'
EARLY_SOURCE='2e7a65ffc200f18bbc5ab08940b9d1b7ba72785ec1feb71b88d1df003b1ba313'


def modules(base):
    folder=base/'releases'/SOURCE
    archive=folder/'SHA256SUMS'
    need(sha(archive)[:16]==SOURCE,'Unknown scoring version')
    for row in archive.read_text().splitlines():
        digest,name=row.split('  ',1)
        p=(folder/name).resolve()
        need(p.is_relative_to(folder.resolve()),'Unexpected package')
        check(p,digest)
    sys.path.insert(0,str(folder/'native'))
    import earlier_total20 as scoring
    check(scoring.__file__,PROGRAM,lf=True)
    return scoring


def read(source,score,early,later):
    early_root=source/'results/native'/EARLY
    late_root=source/'results/joint'/LATE
    head=json.loads(check(early_root/'summary.json',early).read_text())
    need(head['rows']==3518 and not head['labels'] and not head['fit'] and head['raw'] and
         head['excluded']==14 and head['program']==MODULES[0] and head['package']==EARLY_SOURCE and
         head['omissions']==list(range(4)),'Missing earlier roles')
    with np.load(check(Path(os.environ['XVIII'])/'inputs/fixed/prior_earlier.npz',PRIOR))as f:
        valid=f['clean']
        early_q=np.flatnonzero(valid)+score.START
        early_words=f['sm'][valid].astype('U')
        early_group=f['groups'][valid]
        early_fold=f['fold'][valid]
    with np.load(check(source/'inputs/native/clean_words_A/original.npz',WORDS))as f:
        late_q=f['q'];late_fold=f['fold']
        need(f['clear'].all()and len(late_q)==18323,'Late alias')
    result={}
    timing={}
    inputs={}
    target=None
    for clock in ('early','late'):
        parts=[]
        total=0.
        audit=[]
        for role in range(4):
            root=early_root if clock=='early'else late_root
            if clock=='late':
                report=json.loads(check(root/f'{role}.json',later[role]).read_text())
                need(report['role']==role and not any(report[x]for x in ['labels','readout','legacy'])and
                     report['targets']==2117 and report['methods']==list(score.COLUMNS)and
                     report['raw_words']==WORDS and report['script']==MODULES[1]and
                     report['molecular']==LATE_SOURCE,'Mismatched later role')
                card=report['answer']
                total+=report['timing']['molecular']
                mask=late_fold==role
                expect=late_q[mask]
            else:
                card=head['blocks'][str(role)]
                need(card['role']==role,'Wrong earlier role')
                mask=early_fold==role
                expect=early_q[mask]
            keys=['q','eligible','fold','fp','clear',*score.COLUMNS]
            if clock=='early':keys.append('smiles')
            with np.load(check(root/f'{role}.npz',card['packet']),allow_pickle=False)as f:
                x={k:f[k]for k in keys}
            for key,value in x.items():
                need(score.c.sig(value)==card['columns'][key], 'A prediction field changed')
            score.c.eq(expect,x['q'])
            need((x['fold']==role).all()and x['clear'].all()and
                 x['fp'].shape==(len(expect),5,256)and x['fp'].dtype=='u1','Wrong alias or molecule')
            if clock=='early':score.c.eq(x['smiles'],early_words[mask])
            if target is None:target=x['eligible']
            score.c.eq(target,x['eligible'])
            for key in score.COLUMNS:
                a=x[key]
                need(a.shape==(len(expect),10) and np.isin(a,target).all()and
                     np.all(np.diff(np.sort(a,1),axis=1)>0),'Invalid assignment')
            parts.append(x)
            audit.append(dict(omitted=role,rows=len(expect),issued=card['packet'],
                              fingerprints=card['columns']['fp']))
        inputs[clock]=audit
        timing[clock]=head['duration'] if clock=='early'else total
        q=np.concatenate([x['q']for x in parts])
        index=np.argsort(q)
        expected=early_q if clock=='early'else late_q
        score.c.eq(q[index],expected)
        result[clock]={k:np.concatenate([x[k]for x in parts])[index]for k in score.COLUMNS}
        result[clock].update(q=expected,eligible=target)
    result['early']['groups']=early_group
    return result,inputs,timing


def historical(score,x):
    d=score.c.XX/'results/native'/PAST
    early=score.c.note(d/'summary.json',PACK)
    ref=dict(early=score.c.read(check(d/'direct.npz',early['outputs']['direct'])),
             late=score.signed(x['early']['eligible']))
    changes={}
    for clock in ref:
        for key in ('q','eligible'):
            score.c.eq(x[clock][key],ref[clock][key])
        diff={}
        for name in score.COLUMNS:
            u=ref[clock][name];v=x[clock][name]
            diff[name]=dict(cells=u.size,changes=int((u!=v).sum()),
                lists=int(np.any(u!=v,1).sum()),leaders=int((u[:,0]!=v[:,0]).sum()),
                membership=int(np.any(np.sort(u,axis=1)!=np.sort(v,axis=1),1).sum()))
        changes[clock]=diff
    return changes


def assess(source,early,later):
    scorer=modules(source)
    inputs,proof,durations=read(source,scorer,early,later)
    delta=historical(scorer,inputs)
    # First access to any receiver labels is inside outcomes, after all
    # eight role inventories, prediction signatures and orders have passed.
    known=scorer.outcomes(inputs['early'],inputs['late'])
    bank=inputs['early']['eligible']
    data={name:np.concatenate([inputs['late'][name],inputs['early'][name]]) for name in scorer.COLUMNS}
    isearly=known['q']>=scorer.START
    series={'early':isearly,'late':~isearly,'pooled':np.ones(len(isearly),bool)}
    ledger=[];paired=[];folds=[]
    for label,mask in series.items():
        obj=scorer.population(known,mask,bank)
        ranks={k:v[mask]for k,v in data.items()}
        values={name:scorer.measures(obj,x)for name,x in ranks.items()}
        for name,m in values.items():
            ledger.append(dict(clock=label,method=name,**scorer.summary(obj,m,np.ones(len(obj.q),bool))))
            for k in range(4):
                folds.append(dict(clock=label,method=name,role=k,**scorer.summary(obj,m,obj.fold==k)))
        for a,b in scorer.PAIRS:
            result=scorer.compare(obj,ranks[a],ranks[b],values[a],values[b])
            trans=result['old_new_weak_unmeasured_active']
            for metric,v in result['paired'].items():
                paired.append(dict(clock=label,method=a,reference=b,metric=metric,
                    lists=result['changed_lists'],first=result['changed_leader'],membership=result['changed_sets'],
                    affected_groups=result['affected_groups'],weak_to_active=trans[0][2],active_to_weak=trans[2][0],
                    unknown_to_active=trans[1][2],active_to_unknown=trans[2][1],**v))
    out=scorer.destination()
    tables={name:scorer.write(out,name,data)for name,data in [('metrics',ledger),('paired',paired),('folds',folds)]}
    note=dict(worker=sha(__file__),source=SOURCE,scorer=PROGRAM,programs=MODULES,earlier=early,
              later=later,earlier_model=EARLY_SOURCE,later_adapter=LATE_SOURCE,
              words=WORDS,prior=PRIOR,inputs=proof,changed=delta,seconds=durations,targets=scorer.TARGETS,
              panels=[3518,18323],alerts=[14,1],coordinates=2117,top=10,tables=tables,
              alternate_input=False,receiver_fitting=False,external_validation=False)
    durable(out/'summary.json',note)
    print('Scored signed ordered slates',sha(out/'summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('early')
    p.add_argument('later',nargs=4)
    a=p.parse_args()
    need(all(re.fullmatch(r'[a-f0-9]{64}',v)for v in [a.early,*a.later]),'Missing digest')
    assess(Path(os.environ['XX']),a.early,a.later)

