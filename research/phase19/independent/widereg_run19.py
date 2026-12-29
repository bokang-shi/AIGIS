"""Verify both paired graph paths using established role-zero examples."""
import os,sys,time,argparse,json
from pathlib import Path
import numpy as np
import torch
import skeleton_runtime19 as runtime
from skeleton_expected19 import MANIFEST
from widereg_expected19 import CHOICES as PROOF,EXPECTED,SERVICE
from equivalence_runtime19 import TRAINED
from threadpoolctl import threadpool_limits

OLD='2d09b765f7d9dd42'
MOVERS='cc464c85fb843f8c062b6064d10d616b5f8b096e5a5d7d4287bdd2de1e561818'
STORE='c9d5a7ead230134ce9b1110ed87c14c4d2a02ca2fb9f8a40f75c3e2ed09a52b9'
ROOT=Path(os.environ['XIX'])
HERE=Path(__file__).resolve().parent

def prepare():
    with open(ROOT/'releases'/OLD/'SHA256SUMS')as stream:items=stream.read().splitlines()
    folder=ROOT/'releases'/OLD
    assert runtime.checksum(folder/'SHA256SUMS')[:16]==OLD
    for row in items:
        key,path=row.split('  ',1)
        assert '..'not in Path(path).parts and not Path(path).is_absolute()
        runtime.verified(folder/path,key)
    sys.path.insert(0,str(folder/'series'))
    import extended_run19 as prev
    runtime.verified(prev.__file__,'84066b8c3ec190f3a8c25f177260c24464efa1fc4a10fe964cb151910324b3cb')
    head,routing,Forest,api,Clock,cp,menus=prev.connect()
    sys.path.insert(0,str(HERE))
    import widereg_path19 as active
    assert api is active.previous
    return head,routing,Forest,api,Clock,cp,menus,active

def load(threads,live):
    started=time.monotonic()
    head,routing,Forest,api,Clock,cp,menus,active=prepare()
    raw=api.act.installed()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    svc=api.load(ROOT/'workstation',Path(os.environ['WORK'])/'phase17/input/measured.npy',os.environ['TMPDIR'],threads)
    print('STUDY',time.monotonic()-started,flush=True)
    api.attach(svc,Clock(ROOT,svc,threads))
    print('CLOCK',time.monotonic()-started,flush=True)
    active.attach(svc,ROOT,MANIFEST,os.environ['TMPDIR'],threads)
    print('GRAPH',time.monotonic()-started,flush=True)
    predictor=forest=None
    if live:
        forest=Forest(ROOT/'inputs/joint/portable_service/fold0',api.act.app.PROJECT,threads=threads)
        np.testing.assert_array_equal(forest.app.ok,svc.model.codes[:-1]>=0)
        predictor,_=active.initialize(raw,svc,threads,forest)
    from types import SimpleNamespace
    return SimpleNamespace(raw=raw,head=head,service=svc,routing=routing,temporal=api,active=active,forest=forest,
                           controls=cp,menus=menus,predictor=predictor,threads=threads)

def fixture(app,rows):
    src,signature=(('component/service/component0.npz',MOVERS)if rows==112 else
                   ('connected54/cases.npz',app.controls.FIXTURE))
    return app.raw.read(app.raw.checked(ROOT/'workstation/joint'/src,signature))

def digest(x):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()
def results(task):
    case=os.environ['PBS_JOBID']
    here=ROOT/'results/independent/widereg/replay'/task/os.environ['REL']/case
    here.mkdir(parents=True,exist_ok=False)
    return here

def run(mode,rows):
    started=time.monotonic();live=mode=='live'
    nt=min(6,int(os.environ['THREADS']))
    home=results(mode+'_'+str(rows))
    app=load(nt,live)
    f=fixture(app,rows)
    queries=f['rows'];labels=EXPECTED[str(rows)];strings=f['smiles'].tolist()
    assert digest(queries.astype('<i8'))==labels['identities'] and len(queries)==rows
    if live:
        pkt,menus=app.predictor.one(strings,fold=0)
    else:
        (pkt,menus),inputs=app.active.activation(app.raw,f,app.service,nt)
    reference=runtime.read(runtime.verified(ROOT/'workstation/independent/skeleton/shifts.npz',STORE))
    np.testing.assert_array_equal(pkt.native,reference['native'][queries])
    readings={};matches={};cases={}
    assert set(pkt.skeleton)=={'anonymous','typed','exclude_anonymous','neural_paired','neural_permuted','w_typed','w_typed_null','w_anonymous'}
    for name,motion in pkt.skeleton.items():
        assert motion.shape==pkt.native.shape and np.isfinite(motion).all()
        assert not motion[pkt.blocked].any()and not motion[pkt.native<0].any()
        if name in ('anonymous','typed','exclude_anonymous'):
            err=np.abs(motion-reference[name][queries])
            readings[name]=dict(maximum=float(err.max()),mean=float(err.mean()),
                           quantiles=np.quantile(err,[.5,.9,.99,.999]).tolist())
    for key,want in labels['orders'].items():
        v=menus['admit_true_screen'if key=='original_screen'else key]
        actual=digest(v.astype('<i4'))
        cases[key]=v
        matches[key]=dict(target=want,actual=actual,match=want==actual,
            changed=int((v!=menus['graph']).any(1).sum()))
        assert v.shape==(rows,10) and (np.diff(np.sort(v,1),axis=1)>0).all() and (v>=0).all()
        np.testing.assert_array_equal(v[pkt.blocked],menus['graph'][pkt.blocked])
        if key.startswith(('registered_','neutral_','alternative_','permuted_')):
            if key.endswith(('_native','_admitted')):
                before=menus[key.rsplit('_',1)[0]]
                np.testing.assert_array_equal(before[:,:5],v[:,:5])


    repeat={}
    if not live:
        from compact_service19 import centre
        packed,native,features,names,center,approved=inputs
        print('CHECKING ORDER',flush=True)
        for name,indices in [('singleton',[0]),('reversed',[rows-1,3,0,3,8])]:
            ix=np.array(indices)
            with torch.inference_mode():
                scores=app.service.skeleton.forecast([strings[i]for i in ix],
                            np.ascontiguousarray(packed[ix]),np.ascontiguousarray(native[ix]),
                            np.ascontiguousarray(features[:,ix]),names,0)
            assert set(scores)==set(pkt.skeleton)
            repeat[name]={}
            for arm,score in scores.items():
                delta=centre(native[ix],center[ix],score)
                delta[~approved[ix]]=0.
                repeat[name][arm]=dict(maximum=float(np.abs(delta-pkt.skeleton[arm][ix]).max()),
                                       changed=int((delta!=pkt.skeleton[arm][ix]).sum()))
    payload=dict(rows=queries,**cases,**{k+'_residual':v for k,v in pkt.skeleton.items()})
    dest=home/'cases.npz'
    np.savez_compressed(dest,**payload)
    report=dict(mode=mode,rows=rows,upstream=OLD,history=MANIFEST,source=runtime.checksum(__file__),
         neural=TRAINED,wide=SERVICE,archive=PROOF,held_role=0,diagnostic_graph_drift=readings,parity=matches,
         repeat=repeat,packet=runtime.checksum(dest),outcomes=0,seconds=time.monotonic()-started)
    (home/'summary.json').write_text(json.dumps(report,sort_keys=True,indent=1,allow_nan=False))
    print('OUTPUT',home/'summary.json',runtime.checksum(home/'summary.json'),flush=True)
    assert all(v['match']for v in matches.values()),[k for k,v in matches.items()if not v['match']]
    assert all(v['changed']==0 for g in repeat.values()for v in g.values()),repeat

if __name__=='__main__':
    opts=argparse.ArgumentParser()
    opts.add_argument('mode',choices=['activations','live'])
    opts.add_argument('--rows',type=int,choices=[54,112],default=54)
    args=opts.parse_args()
    with threadpool_limits(1):run(args.mode,args.rows)

