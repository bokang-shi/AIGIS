"""Create or check a checksum list for the complete molecular kernel supplement.

All paths are relative to native/. No private models, historical training
records, per-molecule forecasts or credentials are included. The native
molecular backend and earlier screens have their own authorizations.
"""
from pathlib import Path
import argparse,hashlib,json

ROOT=Path(__file__).resolve().parent
SERVICE='b1ad5d466c598ff3221f264fc67cbd3e768004c4a2f93bde92f8c93c4de3c4f0'
DEST=ROOT/'evidence/kernel_public.json'


def fingerprint(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def evidence():
    path='evidence/kernel_service.json'
    if fingerprint(ROOT/path)!=SERVICE:raise ValueError('Altered service index')
    current=json.loads((ROOT/path).read_text('utf8'))
    groups=dict(
       implementation=sorted(current['source_lf']),
       resources=[path,'chemical_assets20.py'],
       research=['DUAL_CHEMISTRY.md','RESIDUAL_PLAN.md','TAIL_PLAN.md',
             'chemical_learn20.py','chemical_train20.py','chemical_issue20.py','chemical_results20.py',
             'chemistry_audit20.py','chemical_probe20.py','error_paired20.py','error_calibrate20.py',
             'error_issue20.py','error_results20.py','tail_pack20.py','tail_train20.py',
             'tail_io20.py','tail_live20.py','tail_results20.py','tail_issue20.py'],
       checks=['verify_chemical20.py','kernel_public20.py','KERNEL_RESULTS.md',
               'KERNEL_ABLATION.md','CHEMICAL_ERROR.md','POSTERIOR.md'],
       aggregate=['evidence/kernel_'+s+'.tsv'for s in ['extension','folds','metrics','paired','pool','subsets']]+
                 ['evidence/kernel_'+s+'.json'for s in ['guard','live','summary']])
    hashes={name:fingerprint(ROOT/name)for members in groups.values()for name in members}
    if len(hashes)!=sum(map(len,groups.values())):raise ValueError('Overlapping source names')
    if not all(hashes[n]==s for n,s in current['source_lf'].items()):
        raise ValueError('Runtime source does not match')
    return dict(root='native',external=current['molecular_backend'],groups=groups,source_lf=hashes,
        scope='Molecular response extension and its earlier calibration code. Requires separately registered upstream studies.',
        callers='Private assemblies use chemistry_clear20.Guard and chemical_live20.Calibrator. No model data included.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--create',action='store_true')
    args=parser.parse_args()
    info=evidence()
    if args.create:
        with DEST.open('x',encoding='utf8',newline='\n')as f:
            json.dump(info,f,sort_keys=True,indent=2)
            f.write('\n')
    if info!=json.loads(DEST.read_text('utf8')):raise ValueError('Changed source')
    print(len(info['source_lf']),fingerprint(DEST))


if __name__=='__main__':main()
