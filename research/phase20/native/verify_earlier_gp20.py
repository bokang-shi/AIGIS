"""Independent, standard-library verification of both clock-specific GP releases."""
from verify_posterior20 import SRC,ROOT,DIRECT,LATE,checked,later,digest,inspect,components
import json

EARLY='b32de55e807b00669c1bffd6f344e847ff738b653cb72e8d757f0bb5d21e2a5f'
FIELDS='78b8a9e17be6b3e11a9f2b224e112d61ee7f045e2174209f074017d67e6e45a4'


def verify():
    if not __debug__:raise RuntimeError('Enable assertions')
    original,late=later()
    records,card=inspect('earlier_gp_',EARLY)
    assert card['late']==DIRECT and card['prior']==LATE and card['checks']==7
    assert card['first']==card['fixed_later']=='protein'and card['roles']==4
    assert card['script']==digest(SRC/'early_results20.py')
    assert card['alerts']==[14,1]and card['n']==21841 and card['positive_n']==18149
    issue=checked('earlier_gp_issued.json',card['early'])
    training=checked('earlier_gp_train.json',issue['model_summary'])
    fields=checked('earlier_gp_cells.json',FIELDS)
    probes=checked('earlier_gp_checks.json',issue['tests'])
    assert training['weights']==issue['models']==card['model']and training['checks']==48
    assert training['earlier']==FIELDS and probes['blocked']and probes['model']=='mean'
    assert issue['program']==digest(SRC/'early_issue20.py')
    assert fields['module']==issue['engine']==digest(SRC/'early_kernel20.py')
    assert fields['worker']==digest(SRC/'early_cells20.py')
    assert fields['plan']==digest(SRC/'EARLY_GP_PLAN.md')
    assert issue['service']==digest(SRC/'early_posterior20.py')
    assert fields['labels']==issue['labels']==0
    assert fields['cases']==794027 and fields['rows']==issue['rows']==3518
    assert fields['roles']==[876,882,880,880]
    assert issue['verified']==104 and issue['targets']==2117
    for key,v in issue['blocks'].items():
        assert v['weights']==training['folds'][key]and v['n']==fields['roles'][int(key)]
    assert fields['proof']['ligand']['max_error']<2e-6
    for check in fields['proof']['protein'].values():
        assert check['err']<2e-9 and check['paired_error']<2e-9 and check['own_signal_change']<2e-9
    assert len(records)==51
    for (panel,variant),row in records.items():
        if panel=='pooled':
            if variant.startswith('both_'):
                base=tail=variant[5:]
            else:
                base='protein'
                tail=variant
            components(row,[late['late',base],records['early',tail]])
        elif variant in ('assigned','permuted','mixture','shuffled_mixture'):
            assert row==original['early',variant]
    for here,before in [('assigned','protein'),('mixture','protein_earlier_mix'),('both_assigned','assigned')]:
        row=records['pooled',here]
        prev=late['pooled',before]
        assert all(value==prev[k]for k,value in row.items()if k!='method')
    return {panel:float(row['map10'])for panel,row in (
         ('early',records['early','protein']),('late',late['late','protein']),('pooled',records['pooled','protein']))}


if __name__=='__main__':
    print('Verified both protein heads',verify())
