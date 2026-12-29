"""Supplementary model and source index for the Tanimoto kernel service.

Use --prepare MODELS SUPPORT FREQUENCY GUARDS with four private manifests,
or --verify ROOT with private assets arranged as in evidence/kernel_service.json.
Only the fresh, role-mean option is described. The earlier clock and the
pre-trained posterior are independent packages with different data scopes.
"""
import argparse
import hashlib
import json
from pathlib import Path

MODEL='be645ce502f6a9c655c14a40d7c724944f4228001954678f1bc2845e73362d90'
FREQUENCY='0dc86adb0dcb26bb3340ea3c2ca7bdac29e0e238993bef03c75cbcb3b637707f'
SUPPORT='89f890930bbf2db2d5b65d90b15e33a571051aec6843cf80b54de07decb1fa32'
GUARDS='eb4b2a81a12782f12a7948a621c029e7260561187fbee41cf8b7b72a318f3775'
SOURCE=Path(__file__).resolve().parent
INDEX=SOURCE/'evidence/kernel_service.json'
LOCATIONS={
    'models':'nDualFit/c5c553cc85773776/346144.pbs-8/deployment',
    'coefficients':'nKernelA/5643fff70b5fe242/346131.pbs-8/support',
    'guards':'nDevGuard/0b31f4e9d662d829/346171.pbs-8',
    'frequency':'nTailFit/ff4eb520ecda8b03/345771.pbs-8/deployment'}
FILES=('chemical_live20.py','chemical_measure20.py','chemical_matrix20.cpp','chemistry_clear20.py',
       'error_live20.py','error_panel20.py','error_scalar20.py',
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


def prepare(fitted,basis,historical,permissions):
    index=read(basis,SUPPORT)
    guard=read(permissions,GUARDS)
    m=read(fitted,MODEL)
    h=read(historical,FREQUENCY)
    if (m['history']!=FREQUENCY or h['sender'] or h['legacy_inputs'] or
        m['kernel']!=index['algorithm'] or m['plan']!=index['plan'] or
        m['stage']+'/support'!=LOCATIONS['coefficients']):
        raise ValueError('Unexpected feature origin')
    model={'manifest.json':MODEL}
    frequency={'manifest.json':FREQUENCY}
    coefficients={'manifest.json':SUPPORT}
    for pair in ('01','02','03','12','13','23'):
        key='omit'+pair
        coefficients[key+'.npz']=index['files'][key]
    if len(index['files'])!=6 or guard['labels'] or guard['roster']!=18323:
        raise ValueError('Unexpected training or alias roster')
    checks={'guards.json':GUARDS,'mean.npz':guard['keys']['mean']}
    for k in range(4):
        report=m['models'][str(k)]
        if report['coefficients']!=SUPPORT:raise ValueError('Unexpected kernel basis')
        frequency[f'group{k}/frequency.npz']=h['fitted'][str(k)]['frequency']
        if sorted(report['models'])!=['assigned','count','rate','rotated']:
            raise ValueError('Changed response controls')
        for key,digest in report['models'].items():
            model[f'group{k}/{key}.txt']=digest
    code={p:hashlib.sha256((SOURCE/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()for p in FILES}
    for key,pin in [('chemical_matrix20.cpp',index['kernel']),('chemical_measure20.py',m['kernel']),
        ('chemistry_clear20.py',guard['method']),('error_scalar20.py',m['features']),
        ('error_panel20.py',m['surface'])]:
        if code[key]!=pin:raise ValueError('Different calibration code '+key)
    return dict(scope='Later Tanimoto supplement to the molecular posterior',
        locations=LOCATIONS,version=1,locations_relative_to='results/native',source_lf=code,
        public_data=False,mode='mean',signature=MODEL,axis=2117,baseline='protein',
        source_release='d59e194bc5e6bf5e',clearance='external raw and neutral alias screening',
        molecular_backend='d7458e299a34158d22740f366bf53523e63b01e9d7f1b875312650f80e20e6bc',
        weights=dict(models=model,coefficients=coefficients,frequency=frequency,guards=checks))


def verify(root,index):
    private={k:root/v for k,v in LOCATIONS.items()}
    actual=prepare(private['models']/'manifest.json',private['coefficients']/'manifest.json',
                   private['frequency']/'manifest.json',private['guards']/'guards.json')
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
    mode.add_argument('--prepare',type=Path,nargs=4)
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

