"""Approved nested predictions and retrieval of molecular-only final inputs."""
from pathlib import Path
from types import SimpleNamespace as Box
import os,json,sys
import numpy as np
import tail_score20 as s
from tail_score20 import demand,sha,sig

PRIOR='jDouble,342879.pbs-8,0c0f1713badcba4b2b55395e5f89e71575aefb831621b9c61152295ece1bf092'
REGISTRATION={
 'assigned':['jCarrierPos','343150.pbs-8','a017a58baad922bb553337428d4ba1d63e8ca563118d983f31fd6ca67d5c6fe6'],
 'permuted':['jCarrierNull','343152.pbs-8','e7529567cd64ff1320bbfbfe1a5e37d8ae1250a53d904b146ceda5ca2eea313c'],
 'unsigned':['jCarrierExpo','343153.pbs-8','58c43f94cafc9beb42815a1bf7ad6fc437fc42c7b2bd30bd7128464c458d9f94']}
SPLIT='f233f75317734ab3d0762fb6268f0de73cd9942c1620b651ab86ea848fdf920c'
ROOT=Path(os.environ['XX'])
HOME=ROOT/'results/native'
TMP=Path(os.environ['SCR'])/'native'
RAW='joint/raw_clean/0bc87b42a3b8a94a/344655.pbs-8'
POST='nSoloDirect/2de787c116a08603/345477.pbs-8'
PIN='8d6d9d2e1ea89feb7dac472678b42c436e09307f1a0038c0835cc67860e84eb9'
PLAN=Path(__file__).with_name('TAIL_PLAN.md')
SEED=375419


def token():
    return '/'.join(os.environ[k]for k in ('UNIT','REL','PBS_JOBID'))


def save(f,data):
    with f.open('x')as out:
        json.dump(data,out,sort_keys=True,indent=1,allow_nan=False,default=lambda x:x.item())
        out.write('\n')
    return sha(f)


def note(path,h):
    demand(sha(path)==h,'Unverified '+path.name)
    return json.loads(path.read_text())


def source():
    demand(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','Require CPU assertions')
    path=ROOT/'releases'/SPLIT[:16]
    inventory=path/'SHA256SUMS'
    demand(sha(inventory)==SPLIT,'Missing protected release')
    for line in inventory.read_text().splitlines():
        h,name=line.split('  ',1)
        file=(path/name).resolve(strict=True)
        demand(file.is_relative_to(path.resolve()) and sha(file)==h,'Protected source differs')
    sys.path.insert(0,str(path/'joint'))
    import carrier_records20 as records
    demand(Path(records.__file__).resolve().parent==(path/'joint').resolve(),'Incompatible source')
    os.environ['PRIOR']=PRIOR
    os.environ['CARRIERS']=json.dumps(REGISTRATION)
    x=records.io.Inputs(raw=False)
    demand(not hasattr(x,'native')and not hasattr(x,'raw')and not hasattr(x,'registered'),
           'Legacy fields prohibited')
    return records,x


def nested(records,x,k,g):
    demand(k!=g,'Never use the final receiver in a fitting example')
    pair=tuple(sorted((k,g)))
    train,approved=records.roles.permission(x,pair)
    demand(not np.isin(x.group[train],x.group[approved]).any(),'Training identity overlap')
    direct,gp=records.mount((k,g),x)
    expected=np.flatnonzero(x.clear&(x.fold==g))
    np.testing.assert_array_equal(expected,direct.q)
    np.testing.assert_array_equal(expected,gp.q)
    np.testing.assert_array_equal(gp.eligible,np.flatnonzero(x.ok))
    demand((~train[expected]).all()and 15874 not in expected,'Unsafe receiver')
    card=dict(training=sig(np.flatnonzero(train)),receiver=sig(expected),axis=sig(gp.eligible),
              gp=gp.pin,head=direct.receipts,omitted=list(pair))
    return Box(head=direct.head,names=tuple(gp.names),posterior=gp.raw,q=expected,
               group=x.group[expected],receipt=card)


def fresh(k):
    """Only the molecule-only logits, from the previously issued SMILES calculation."""
    info=note(HOME/POST/'summary.json',PIN)
    record=info['roles'][str(k)]
    raw=note(ROOT/'results'/RAW/f'{k}.json',record['receipt'])
    demand(not any(raw[z]for z in ('legacy','labels','readout'))and raw['role']==k,
           'Mismatched direct model inputs')
    dense=raw['forecast']
    file=Path(os.environ['SCR'])/RAW/f'{k}.npz'
    demand(sha(file)==record['dense']==dense['packet'],'Different posterior scores')
    keys=['q','fold','eligible','clear','names','posterior',*s.HEAD]
    with np.load(file,allow_pickle=False)as z:
        data={key:z[key]for key in keys}
    for key,v in data.items():
        demand(sig(v)==dense['columns'][key],'Corrupt molecular input')
    demand(data['clear'].all()and (data['fold']==k).all() and len(data['q'])==record['rows']
           and 15874 not in data['q'] and tuple(data['names'])==s.RAW,'Unknown receiver scope')
    return Box(head={key:data[key]for key in s.HEAD},posterior=data['posterior'],
        q=data['q'],axis=data['eligible'],fold=data['fold'],names=tuple(data['names']))


def directory(path):
    path.mkdir(parents=True,exist_ok=False)
    return path

