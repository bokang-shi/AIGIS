"""One signed worker per approved role. Never look up an archived answer here."""
import os,sys,time,json,resource,hashlib
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(os.environ['XX'])
PAIR='d7458e299a34158d22740f366bf53523e63b01e9d7f1b875312650f80e20e6bc'
MIX='2089cc03377a76551704916a6271c12f7c2c6f2ba0bd144f6cec8c836ba3e525'
INPUT='4e29b73fd407dc4513e0bc98af6770b911fcd0a66b077441dbb6e924fc2b86b6'
TEXT='e296372a90ddca031797eb800895bd14387d4ecf704e1969ae6e0bfe6f440157'
DEST='raw_clean'
LAYOUT=(4581,4582,4580,4580)


def signed(digest):
    def pin(path,token):
        with path.open('rb')as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=token:
                raise ValueError('Incompatible implementation')
        return path
    home=(ROOT/'releases'/digest[:16]).resolve()
    for line in pin(home/'SHA256SUMS',digest).read_text().splitlines():
        key,name=line.split('  ',1)
        file=(home/name).resolve()
        assert file.is_relative_to(home)
        pin(file,key)
    return home


def inputs(io,role):
    area=ROOT/'inputs/native/clean_words_A'
    h=json.loads(io.pin(area/'issued.json',INPUT).read_text())
    assert not h['labels'] and not h['order_or_logits'] and h['rows']==sum(LAYOUT) and h['packet']==TEXT
    x=io.read(area/'original.npz',TEXT,'q fold smiles clear')
    np.testing.assert_array_equal(x.q,np.flatnonzero(np.arange(18324)!=15874))
    np.testing.assert_array_equal(np.bincount(x.fold),LAYOUT)
    assert x.clear.shape==x.fold.shape==x.smiles.shape==x.q.shape and x.clear.dtype==bool and x.clear.all()
    where=x.fold==role
    return x.q[where],x.smiles[where].tolist(),x.clear[where]


def extend(molecule,scorer,role):
    """Capture the thirteen official role-local molecular orders without altering inference."""
    parent=type(molecule)
    class Collection(parent):
        def score(self,values,key):
            assert key==role
            raw=super().score(values,key)
            direct=scorer.CarrierScores.decide(values,raw)
            assert tuple(direct)==scorer.COLUMNS
            for name,score in direct.items():
                assert np.isfinite(score).all()and score.shape==(len(values),2117)
                order=self.axis[np.argsort(-score,axis=1,kind='stable')[:,:10]]
                self.orders[name].append(order)
            return raw
    capture=Collection.__new__(Collection)
    capture.__dict__.update(molecule.__dict__)
    capture.orders={name:[] for name in scorer.COLUMNS}
    return capture


def packet(io,directory,key,values,compressed=True):
    path=directory/(key+'.npz')
    path.parent.mkdir(parents=True,exist_ok=True)
    stage=path.with_suffix('.part')
    if path.exists():raise FileExistsError(path)
    with stage.open('xb')as stream:
        (np.savez_compressed if compressed else np.savez)(stream,**values)
    stage.replace(path)
    return dict(packet=io.sha(path),size=path.stat().st_size,columns={k:io.sig(v)for k,v in values.items()})


def main(role,threads):
    tic=time.monotonic()
    pair=signed(PAIR)/'joint'
    sys.path.insert(0,str(pair))
    import pair_service20 as service
    import roster20 as io
    for provider in (service,io):
        assert Path(provider.__file__).resolve().parent==pair
    model=service.Library(ROOT,threads=threads,role=role)
    alternative=signed(MIX)/'native'
    for key in ('carrier20','carrier_features20'):
        io.pin(alternative/(key+'.py'),io.sha(sys.modules[key].__file__))
    sys.path.insert(0,str(alternative))
    import carrier_live20 as scorer
    assert Path(scorer.__file__).resolve().parent==alternative
    q,words,clear=inputs(io,role)
    collector=extend(model.molecule,scorer,role)
    print('Scoring',role,len(q),time.monotonic()-tic,flush=True)
    x=collector.from_strings(words,clear,role=role,batch=16)
    assert x.use.all()and x.role==role
    np.testing.assert_array_equal(x.positions,np.arange(len(q)))
    np.testing.assert_array_equal(x.axis,model.axis)
    molecular={k:np.concatenate(v,0)for k,v in collector.orders.items()}
    assert len(molecular)==13
    clock=time.monotonic()-tic
    print('Molecular',role,len(x.positions),clock,flush=True)
    out=model.apply(x,controls=True,compiled=True)
    assert len(out.orders)==26 and out.voters==len(x.representatives)
    np.testing.assert_array_equal(x.positions,out.positions)
    for answer in (*molecular.values(),*out.orders.values()):
        assert answer.shape==(len(q),10)and np.isin(answer,x.axis).all()
        assert (np.diff(np.sort(answer,axis=1),axis=1)>0).all()
    stamp=Path(DEST)/os.environ['REL']/os.environ['PBS_JOBID']
    here=ROOT/'results/joint'/stamp
    store=Path(os.environ['SCR'])/'joint'/stamp
    common=dict(q=q,eligible=x.axis,fp=x.fp,clear=clear,fold=np.full(len(q),role,'i1'),
                raw=x.raw,neutral=x.neutral)
    summary=packet(io,here,str(role),dict(**common,**molecular,**{'joint__'+key:v for key,v in out.orders.items()}))
    detailed=packet(io,store,str(role),dict(**common,**x.head,posterior=x.posterior,names=np.asarray(x.names)),False)
    info=dict(role=role,rows=len(q),stage=PAIR,molecular=MIX,script=io.sha(__file__),inputs=INPUT,
              service=io.sha(service.__file__),raw_words=TEXT,answer=summary,forecast=detailed,
              methods=list(molecular),menus=list(out.orders),voters=out.voters,
              registered=service.BINDING,prior=service.FORECAST,targets=len(x.axis),
              timing=dict(molecular=clock,total=time.monotonic()-tic),
              labels=False,legacy=False,readout=False,
              peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    token=io.save(here/(str(role)+'.json'),info)
    print('RawClean',role,token,summary['packet'],info['timing']['total'],info['peak_mib'],flush=True)


if __name__=='__main__':
    threads=int(os.environ['THREADS'])
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1,user_api='blas'):
        main(int(os.environ['SLOT'])-1,threads)
