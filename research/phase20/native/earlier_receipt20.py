"""Use four signed fits, isolate their model files, and reissue raw forecasts.

No individual observation or legacy ranking is available to this program.
The chemistry cache is used only as a control against the fresh computation,
with a separate measured output for the historical representation.
"""
from pathlib import Path
import argparse, json, os, re, shutil, time
import numpy as np
import lightgbm as lgb
from carrier20 import c, check, sha, need, census, destination, STATIC
from carrier_live20 import NAMES, COLUMNS
from earlier_inputs20 import N, FOLDS, fields, earlier, PROFILES, EARLY, EarlierBank
from earlier_fit20 import cache, CODE, HISTORY, MODEL, ROOT
from earlier_live20 import Earlier, DRIVERS, representation
from contract20 import durable
HERE=Path(__file__).resolve().parent


def exported(out, q, source, pin, train):
    need(re.fullmatch(r'nEraTrain[A-Z]?/[0-9a-f]{16}/[0-9]+\.pbs-8',train), 'Unknown training result')
    unit, release, job = train.split('/')
    archive = c.XX/'releases'/release
    record = archive/'SHA256SUMS'
    need(sha(record)[:16]==release,'Missing fit archive')
    for entry in record.read_text().splitlines():
        sig, name = entry.split('  ', 1)
        need(not Path(name).is_absolute() and '..' not in Path(name).parts, 'Invalid source')
        check(archive/name, sig)
    for file, digest in CODE.items():
        check(archive/'native'/file, digest, lf=True)
    runner=sha(HERE/'earlier_fit20.py')
    check(archive/'native/earlier_fit20.py', runner)
    log=Path(os.environ['XX'])/'logs/slots'/unit/job/'run.json'
    closed=json.loads(log.read_text())
    need(closed['release']==release and closed['script_sha']==runner and
         closed['program']=='native/earlier_fit20.py' and
         sorted(x['slot'] for x in closed['shards'] if x['returncode']==0)==list(range(1,17)),
         'Training allocation incomplete')
    pack=out/'deployment'
    pack.mkdir()
    records = {}
    fits = {}
    for k in range(4):
        records[str(k)] = {}
        fits[str(k)] = {}
        keep = q['fold']!=k
        shared = None
        active_weight=None
        for name in NAMES:
            folder = ROOT/train/f'group{k}'/name
            path = folder/'summary.json'
            note = json.loads(path.read_text())
            need(not note['pilot'] and note['mode']==name and note['omitted_role']==k and
                 note['training_roles']==[role for role in range(4) if role!=k] and
                 note['inputs']==EARLY and note['curves']==pin and note['census']==source and
                 note['parent']==MODEL and note['history']==HISTORY and note['script']==runner and
                 note['evaluation_labels']==0 and note['old_candidates'] is False and
                 note['iterations']==74 and note['lgb']==lgb.__version__ and
                 note['axis']==c.sig(q['eligible'].astype('i2')) and
                 note['queries']==N-FOLDS[k] and note['cells']==(N-FOLDS[k])*2117 and
                 note['keys']==c.sig(q['q'][keep]) and
                 note['groups']==len(np.unique(q['groups'][keep])), 'Wrong training lineage')
            # List loss needs an on-axis active. Report loss needs any on-axis
            # observation. A query can satisfy the latter alone. The raw
            # labels, row order and signed cell counts must always agree.
            same = tuple(note[key] for key in ['keys','labels','signs','positive','weak','projection'])
            need(shared is None or shared==same, 'Method-specific training subset')
            shared=same
            missing=note['projection']['without_available_active']
            need(missing in (0,1), 'Different historical training coverage')
            group=q['groups'][keep]
            full=np.minimum(1.,(48./np.bincount(group)[group])**.5).astype('f')
            full*=len(full)/full.sum()
            complete=(name=='reports')or(missing==0)
            need((note['weights']==c.sig(full))==complete, 'Unexpected list support')
            if name!='reports':
                need(active_weight is None or note['weights']==active_weight, 'Active loss weight mismatch')
                active_weight=note['weights']
            dst=pack/f'group{k}'/name
            dst.mkdir(parents=True)
            assets = note['assets']
            need(set(assets)=={'list','sign'},'Missing model')
            for key,h in assets.items():
                filename=key+'.txt'
                shutil.copyfile(check(folder/filename,h),dst/filename)
                check(dst/filename,h)
            records[str(k)][name]=assets
            fits[str(k)][name]=dict(weight=note['weights'],scope='all observed' if name=='reports' else 'on-axis active',without_active=missing,report=sha(path),rows=note['queries'],positive=note['positive'],
                                    weak=note['weak'],groups=note['groups'],terms=note['terms'],
                                    loss=[note['loss'][0],note['loss'][-1]])
    library = EarlierBank(c.THREADS)
    data = c.read(earlier(), *PROFILES)
    data['primary'] = library.primary
    c.eq(library.eligible, q['eligible'])
    with (pack/'bank.npz').open('xb')as file:
        np.savez_compressed(file,**data)
    card = dict(axis='early', inputs=EARLY, registry=STATIC, files=census.SIGNED,
                source={k:sha(HERE/k) for k in DRIVERS}, bank=sha(pack/'bank.npz'),
                fields={k:c.sig(v) for k,v in data.items()}, assignment=library.info.stats['assignment'],
                eligible=library.eligible.tolist(), includes_queries=False, includes_evaluation_labels=False,
                old_candidates=False, roles=records, solver=runner, registration=library.components)
    durable(pack/'model.json', card)
    return pack,sha(pack/'model.json'),fits,sha(log)


def issue(source, pin, train):
    start=time.monotonic()
    q=fields()
    mat,meta=cache(source,pin,q)
    out=destination()
    pack,pack_pin,training,log=exported(out,q,source,pin,train)
    c.log('Package',pack_pin)
    session=Earlier(pack,pack_pin,c.THREADS)
    c.eq(session.eligible, q['eligible'])
    ncap=min(128,4*c.THREADS)
    fp=representation(q['words'])
    mirror=representation(q['words'],remove_stereo=True)
    c.eq(mirror,q['fp'])
    c.eq(mirror[:,:3],fp[:,:3])
    c.eq(c.sig(fp),meta['packed'])
    changed=(fp!=mirror).any((1,2))
    need(int(changed.sum())==888, 'Wrong molecular definitions')
    clear=q['clear']
    need(session.carrier.permitted(fp,clear).all() and
         session.carrier.permitted(mirror,clear).all(),'Identity alert')
    ranks = {k:np.full((N,10),-1,'i2') for k in COLUMNS}
    replica = {k:v.copy() for k,v in ranks.items()}
    scores = {m:np.empty((N,2117),'f4') for m in NAMES}
    verify = []
    for k in range(4):
        row=np.flatnonzero(q['fold']==k)
        need(len(row)==FOLDS[k],'Wrong role coverage')
        for i in range(0,len(row),ncap):
            ix=row[i:i+ncap]
            z=session.carrier.scan(fp[ix],clear[ix])
            c.eq(z,mat[ix])
            order,values=session.evaluate(z,k,10)
            for key in ranks:
                ranks[key][ix]=order[key]
                replica[key][ix]=order[key]
            for m in NAMES:
                scores[m][ix]=values[m+'_sign']
            if not i:
                probes=[[0],[7,1,4,0,7,3,1]]
                for check_ids in probes:
                    sel=ix[check_ids]
                    fresh, raw=session.predict([q['words'][v]for v in sel],clear[sel],
                                              role=k,chunk=3)
                    for key in order:c.eq(fresh[key],order[key][check_ids])
                    for key in raw:c.eq(raw[key],values[key][check_ids])
                    verify.append(dict(omitted=k,count=len(sel),orders=len(order),scores=len(raw)))
            alt=ix[changed[ix]]
            if len(alt):
                reflected,_=session.score(mirror[alt],clear[alt],role=k,chunk=ncap)
                for key in replica:replica[key][alt]=reflected[key]
        c.log('Issued',k,len(row))
    for key in ranks:
        for choice in (ranks[key],replica[key]):
            need(np.isin(choice,q['eligible']).all() and np.all(np.diff(np.sort(choice,axis=1),axis=1)>0),
                 'Invalid target order')
        c.eq(ranks[key][~changed],replica[key][~changed])
    need(len(verify)==8,'Missing role test')
    for name,values in [('direct',ranks),('mirror',replica),('sign',scores)]:
        with (out/(name+'.npz')).open('xb')as f:
            np.savez_compressed(f,q=q['q'],eligible=q['eligible'],**values)
    note = dict(model=pack_pin,fit=train,closure=log,training=training,clock='earlier',
                roster=c.sig(q['q']), queries=N, folds=list(FOLDS), blocked=14, labels=0,
                source=source,pin=pin,checked=verify,fields=list(COLUMNS),worker=sha(__file__),
                different_chemistry=int(changed.sum()),direct_sources=c.sig(fp),mirror_sources=c.sig(mirror),
                fingerprint_changes=(fp!=mirror).any(2).sum(0).tolist(), repeated_scores=N*2117*12*11,
                outputs={k:sha(out/(k+'.npz'))for k in ('direct','mirror','sign')},
                seconds=round(time.monotonic()-start,4))
    durable(out/'summary.json', note)
    c.log('Closed',sha(out/'summary.json'),note['seconds'])


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('pin')
    p.add_argument('fit')
    a=p.parse_args()
    issue(a.source,a.pin,a.fit)

