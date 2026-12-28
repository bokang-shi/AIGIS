"""Enumerate incremental files for the matched receptor experiment."""
import argparse
import json
from pathlib import Path
from kernel_public20 import fingerprint, evidence

ROOT = Path(__file__).resolve().parent
PARENT = '99a8bfbaa71f74b10b65fff6003b2194b27e66b4df308acc1bb82cd85afae61d'
SAVEPATH = ROOT/'evidence/axis_public.json'


def manifest():
    base = ROOT/'evidence/kernel_public.json'
    if fingerprint(base)!=PARENT or json.loads(base.read_bytes())!=evidence():
        raise ValueError('Invalid prior release')
    groups = dict(runtime=['chemical_axes20.py','chemical_projection20.py','local_only20.py'],
                  study=['chemical_refit20.py','chemical_axis_issue20.py','chemical_axis_read20.py',
                         'local_audit20.py','chemical_direct_check20.py','chemical_common20.py',
                         'chemical_distance20.py','chemical_cross20.py'],
                  checks=['RECEPTOR_ABLATION.md','verify_axis20.py','verify_common20.py',
                          'KERNEL_DISTANCE.md','verify_distance20.py','verify_cross20.py','axis_public20.py'],
                  reports=['evidence/axis_'+name+'.tsv'
                           for name in ('metrics','paired','folds','movement','subsets','pool')] +
                          ['evidence/axis_'+name+'.json'
                           for name in ('summary','issued','fit','models','probe','query')]+
                          ['evidence/axis_common_'+name for name in ('decomposition.tsv','scope.tsv','summary_rows.tsv',
                                                                     'locked.json','summary.json')]+
                          ['evidence/axis_history_events.tsv','evidence/axis_history_summary.json',
                           'evidence/axis_cross_bands.tsv','evidence/axis_cross_summary.json'])
    names = [name for group in groups.values() for name in group]
    if len(names)!=len(set(names)) or set(names)&set(evidence()['source_lf']):
        raise ValueError('Overlapping files')
    return dict(root='native', parent={'evidence/kernel_public.json':PARENT},
                scope='Later 18323 held-role receptor ablation. Public source and aggregate measurements only.',
                external={'biology/attribution20.py':'229a149694bb1f7d22a834eb20ec9170be12dc72bd8d637ad168a62d7d6fd233',
                          'biology/closest20.cpp':'ceeb339e09d74de31ba0bae4e3a37c61dfc9d3c7708996fb7616f184cb05a64f'},
                groups=groups, source_lf={name:fingerprint(ROOT/name) for name in names})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--create',action='store_true')
    options=cli.parse_args()
    data=manifest()
    if options.create:
        with SAVEPATH.open('x',encoding='utf8',newline='\n') as out:
            json.dump(data,out,sort_keys=True,indent=2)
            out.write('\n')
    if data!=json.loads(SAVEPATH.read_bytes()):
        raise ValueError('Unregistered change')
    print(len(data['source_lf']),fingerprint(SAVEPATH))

