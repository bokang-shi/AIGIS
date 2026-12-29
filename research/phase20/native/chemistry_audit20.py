"""Produce and challenge private alias vetoes on chemically independent examples."""
from pathlib import Path
import os,sys,json,time
import numpy as np
import chemistry_clear20 as guard
import posterior_one20 as primary
import tail_io20 as io
from tail_score20 import sha,sig,demand

PACKAGE='03517fd72b39a8891ba8837db3c89ead12007c5fff177758206471540e9ecd2f'
INPUT='ca4f143f82e7f5765f8625b6ea84578be1b12cda6b0b35763664f12698ef0656'
SPELL='c7d630e687d80ecd6cb47685def8d277818a44abbfafb8279623770def2531ee'
DIRECT='890f443222d3b1e85918bb96d7ae8a6bb40c24ac2a5ecb85133424282fe5ffe4'


def canonical():
    folder=io.ROOT/'releases'/PACKAGE[:16]
    for s in primary.pin(folder/'SHA256SUMS',PACKAGE).read_text().splitlines():
        value,name=s.split('  ',1)
        path=(folder/name).resolve(strict=True)
        demand(path.is_relative_to(folder.resolve()),'Invalid deployment path')
        primary.pin(path,value)
    sys.path.insert(0,str(folder))
    from research.phase20 import direct
    demand(sha(direct.__file__)==DIRECT,'Changed direct model')
    p=primary.pin(io.ROOT/'workstation/integration/example22.json',INPUT)
    q=direct.DirectRequest.parse(json.loads(p.read_text()))
    raw=('\n'.join(q.smiles)+'\n').encode('ascii')
    demand(direct.digest(raw)==SPELL,'Unexpected chemistry example')
    return direct,list(q.smiles)


def run():
    start=time.monotonic()
    home=io.directory(io.HOME/io.token())
    # Only keys, role membership and packed chemistry. Labels are never loaded.
    original=io.note(io.HOME/io.POST/'summary.json',io.PIN)
    parts=[]
    for k in range(4):
        base=io.ROOT/'results'/io.RAW
        old=io.note(base/f'{k}.json',original['roles'][str(k)]['receipt'])
        with np.load(primary.pin(base/f'{k}.npz',old['answer']['packet']),allow_pickle=False)as f:
            parts.append({key:f[key]for key in ('fold','clear','raw','neutral','fp','q')})
        demand(parts[-1]['clear'].all()and np.all(parts[-1]['fold']==k),'Unapproved chemistry')
    x={name:np.concatenate([z[name]for z in parts])for name in parts[0]}
    np.testing.assert_array_equal(np.sort(x['q']),np.delete(np.arange(18324),15874))
    raw,neutral,fp,fold=[x[k]for k in ('raw','neutral','fp','fold')]
    signatures={}
    for case in ['mean',0,1,2,3]:
        use=np.ones(len(fold),bool)if case=='mean'else fold!=case
        projected=guard.index(raw[use],neutral[use],fp[use])
        output=home/f'{case}.npz'
        with output.open('xb')as h:np.savez(h,**projected)
        signatures[str(case)]=sha(output)
        screen=guard.Guard(output,sha(output))
        np.testing.assert_array_equal(screen.check(raw,neutral,fp,x['clear']),~use)
    digest=io.save(home/'guards.json',dict(keys=signatures,method=sha(guard.__file__),
         fits=io.PIN,roster=18323,labels=False,chemical_keys=False))
    direct,words=canonical()
    model=primary.Independent(threads=8)
    f=model.engine.generator.chemistry(words)
    a,b=model.api.aliases.keys(words,f)
    ok=direct.clearance(a,b,f,direct.history())
    current=guard.Guard(home/'mean.npz',signatures['mean'])
    revised=current.check(a,b,f,ok)
    reject=guard.keys(a,b,f)
    z=model.engine.offer(f,a,b,revised,role='mean',batch=8)
    demand(not (z.use&~revised).any(),'Widened chemistry scope')
    summary=dict(script=sha(__file__),launcher=PACKAGE,example=SPELL,guards=digest,sources=io.PIN,
      labels=0,method=sha(guard.__file__),elapsed=time.monotonic()-start,history_ok=int(ok.sum()),
      primary_overlap=int((np.isin(reject[2],current.primary)&ok).sum()),
      connectivity_overlap=int(((np.isin(reject[0],current.links)|np.isin(reject[1],current.links))&ok).sum()),
      revised=int(revised.sum()),accepted=int(z.use.sum()),unique=len(z.representatives),
      veto=z.use.size-int(z.use.sum()),authorized=sig(z.use),calibration_checks=len(fold)*5)
    print('Clearance',io.save(home/'summary.json',summary),digest,summary,flush=True)


if __name__=='__main__':run()

