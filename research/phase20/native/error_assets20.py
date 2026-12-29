"""Create or verify the portable supplement to the original molecular posterior.

Run with --prepare MODELS FREQUENCY once from the two verified training
manifests, or --verify ROOT against a deployer's own private directories.
The coefficients root has no separate metadata file. Its four hashes are
already bound into the checked model index. No score arrays are needed.
"""
import argparse
import hashlib
import json
from pathlib import Path

MODEL='d40ea30bf78bcd93a96547aa787abb0e4c002ffc01c8372f81658434b59c8a39'
FREQUENCY='0dc86adb0dcb26bb3340ea3c2ca7bdac29e0e238993bef03c75cbcb3b637707f'
SOURCE=Path(__file__).resolve().parent
INDEX=SOURCE/'evidence/error_service.json'
LOCATIONS={
    'models':'nErrFit/2557f795877c8c4c/345999.pbs-8/deployment',
    'coefficients':'nErrLearnB/60be837052c48b78/345966.pbs-8/coefficients',
    'frequency':'nTailFit/ff4eb520ecda8b03/345771.pbs-8/deployment'}
FILES=('error_fields20.py','error_live20.py','error_panel20.py','error_scalar20.py',
       'tail_score20.py','posterior_one20.py')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()


def read(path,expected):
    if sha(path)!=expected:
        raise ValueError('Changed deployment digest')
    return json.loads(path.read_text(encoding='utf8'))


def prepare(fitted,historical):
    m=read(fitted,MODEL)
    h=read(historical,FREQUENCY)
    if (m['history']!=FREQUENCY or h['sender'] or h['legacy_inputs'] or
        m['stage']+'/coefficients'!=LOCATIONS['coefficients']):
        raise ValueError('Unexpected feature origin')
    model={'manifest.json':MODEL}
    frequency={'manifest.json':FREQUENCY}
    coefficients={}
    for k in range(4):
        report=m['models'][str(k)]
        coefficients[f'chemistry{k}.npz']=report['coefficients']
        frequency[f'group{k}/frequency.npz']=h['fitted'][str(k)]['frequency']
        if sorted(report['models'])!=['assigned','count','rate','rotated']:
            raise ValueError('Changed response controls')
        for key,digest in report['models'].items():
            model[f'group{k}/{key}.txt']=digest
    code={p:hashlib.sha256((SOURCE/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()for p in FILES}
    return dict(scope='Additional chemistry scorer on top of the pinned molecular posterior',
        locations=LOCATIONS,version=1,locations_relative_to='results/native',source_lf=code,
        public_data=False,mode='mean',signature=MODEL,axis=2117,baseline='protein',
        source_release='425a9cfa22f5d25c',clearance='external raw and neutral alias screening',
        molecular_backend='d7458e299a34158d22740f366bf53523e63b01e9d7f1b875312650f80e20e6bc',
        weights=dict(models=model,coefficients=coefficients,frequency=frequency))


def verify(root,index):
    private={k:root/v for k,v in LOCATIONS.items()}
    actual=prepare(private['models']/'manifest.json',private['frequency']/'manifest.json')
    if index!=actual:raise ValueError('Changed manifest')
    total=0
    count=0
    for name,items in index['weights'].items():
        for suffix,pin in items.items():
            file=private[name]/suffix
            if sha(file)!=pin:raise ValueError('Changed resource '+file.name)
            total+=file.stat().st_size
            count+=1
    return dict(files=count,bytes=total,sha256=sha(INDEX))


def main():
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',type=Path,nargs=2)
    mode.add_argument('--verify',type=Path)
    a=ap.parse_args()
    if a.prepare:
        record=prepare(*a.prepare)
        with INDEX.open('x',encoding='utf8',newline='\n')as f:
            json.dump(record,f,sort_keys=True,indent=2)
            f.write('\n')
        print('Deployment index',sha(INDEX))
    else:
        print(json.dumps(verify(a.verify,json.loads(INDEX.read_text())),sort_keys=True))


if __name__=='__main__':main()

