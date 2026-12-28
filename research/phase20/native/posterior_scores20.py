"""Score sealed individual decisions only, after the raw carrier controls."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import numpy as np
from contract20 import sha,check,need,durable
from posterior_one20 import NAMES,MODEL,RELEASE
import raw_both20 as original

CONTROL='nRawBoth/6e21f57455e71512/344769.pbs-8'
STAMP='2725c67aeef9a41c3af571c2ac086f20462485986062ead637c6af263773c7dc'
PAIRS=(('protein','assigned'),('protein','direct'),('protein','scrambled'),
       ('protein','consensus'),('protein','panel'),('direct','assigned'),
       ('consensus','direct'),('consensus','relocated'),('consensus','panel'),
       ('biology','separate'),('biology','shuffled'),('biology','protein'),
       ('panel_mix','panel_control'),('panel_mix','consensus'),
       ('panel_mix','mixture'),('protein','mixture'))


def forecasts(home,stage,proof):
    root=home/'results/native'
    current=root/stage
    card=json.loads(check(current/'summary.json',proof).read_text())
    baseline=json.loads(check(root/CONTROL/'summary.json',STAMP).read_text())
    need(sha(original.__file__)==baseline['worker'],'Raw carrier implementation changed')
    need(card['inputs']==baseline['words'] and card['methods']==list(NAMES)
         and card['service']==sha(Path(__file__).with_name('posterior_one20.py'))
         and card['weights']==MODEL and card['engine']==RELEASE
         and card['eligible']==2117 and card['later']==18323 and card['checked']==183230
         and not any(card[x]for x in ('fitted','sender','labels','old_proposals')),
         'Unexpected single-molecule prediction contract')
    for k in range(4):
        r=card['roles'][str(k)]
        need(r['receipt']==baseline['later'][k]and r['earlier']==baseline['inputs']['late'][k]['issued'],
             'Inconsistent raw sources')
    scorer=original.modules(home)
    packets,inventory,_=original.read(home,scorer,baseline['earlier'],baseline['later'])
    need(inventory==baseline['inputs'],'Different raw carrier roster')
    with np.load(check(current/'orders.npz',card['packet']))as f:
        scorer.c.eq(f['q'],packets['late']['q'])
        scorer.c.eq(f['eligible'],packets['late']['eligible'])
        scores={name:f[name]for name in NAMES}
        folds=f['fold']
    for key,z in scores.items():
        need(z.shape==(18323,10)and z.dtype.kind=='i'and np.isin(z,packets['late']['eligible']).all() and
             np.all(np.diff(np.sort(z,axis=1),axis=1)>0),'Invalid target membership')
    reference=check(root/CONTROL/'metrics.tsv',baseline['tables']['metrics'])
    # Receiver evaluation begins only after verification of both issued inventories.
    observed=scorer.outcomes(packets['early'],packets['late'])
    scorer.c.eq(observed['fold'][:len(folds)],folds)
    return observed,scorer,packets,scores,card,reference


def run(stage,digest):
    root=Path(os.environ['XX'])
    observed,scorer,packets,scores,meta,ref=forecasts(root,stage,digest)
    n=meta['later']
    early=packets['early']
    late=packets['late']
    full={name:np.concatenate([late[name],early[name]],axis=0)for name in scorer.COLUMNS}
    population={'late':np.arange(n),'pooled':np.arange(len(observed['q']))}
    ledger=[];paired=[];folds=[]
    for label,ix in population.items():
        obj=scorer.population(observed,ix,late['eligible'])
        ranks={key:z[ix]for key,z in full.items()}
        ranks.update({name:np.concatenate([z,early['assigned']],axis=0)[ix]for name,z in scores.items()})
        pairs=list(PAIRS)
        if label=='pooled':
            # Every main posterior has the same earlier assigned carrier.
            # Compare two expressly identified sensitivity runs separately.
            ranks['protein_earlier_mix']=np.concatenate([scores['protein'],early['mixture']])
            ranks['consensus_earlier_mix']=np.concatenate([scores['consensus'],early['mixture']])
            pairs.extend([('protein_earlier_mix','protein'),('consensus_earlier_mix','consensus')])
        values={name:scorer.measures(obj,z)for name,z in ranks.items()}
        for name,m in values.items():
            ledger.append(dict(clock=label,method=name,**scorer.summary(obj,m,np.ones(len(ix),bool))))
            for k in range(4):
                folds.append(dict(clock=label,method=name,role=k,**scorer.summary(obj,m,obj.fold==k)))
        for a,b in pairs:
            tested=scorer.compare(obj,ranks[a],ranks[b],values[a],values[b])
            t=tested['old_new_weak_unmeasured_active']
            for field,interval in tested['paired'].items():
                paired.append(dict(clock=label,method=a,reference=b,metric=field,
                    lists=tested['changed_lists'],first=tested['changed_leader'],membership=tested['changed_sets'],
                    affected_groups=tested['affected_groups'],weak_to_active=t[0][2],active_to_weak=t[2][0],
                    unknown_to_active=t[1][2],active_to_unknown=t[2][1],**interval))
    prior={(r['clock'],r['method']):r for r in csv.DictReader(ref.open(),delimiter='\t')}
    audited=0
    for row in ledger:
        key=(row['clock'],row['method'])
        if key in prior:
            need(all(str(v)==prior[key][k]for k,v in row.items()),'Old carrier metrics drifted')
            audited+=1
    need(audited==26,'Missing old carrier metrics')
    out=scorer.destination()
    tables={name:scorer.write(out,name,data)for name,data in [('metrics',ledger),('paired',paired),('folds',folds)]}
    receipt=dict(worker=sha(__file__),prior=STAMP,raw=digest,packet=meta['packet'],engine=RELEASE,
                 compared=audited,rules=list(NAMES),main='protein',primary_earlier='assigned',
                 late=18323,early=3518,active=18149,alerts=15,external_validation=False,
                 target_mask=scorer.TARGETS,tables=tables,fit_here=False)
    durable(out/'summary.json',receipt)
    print('Posterior readout',sha(out/'summary.json'),flush=True)


if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('stage')
    cmd.add_argument('digest')
    a=cmd.parse_args()
    run(a.stage,a.digest)

