"""D core, 100 approved drugs and historical development only. No public labels."""
from pathlib import Path
import os, sys, json, hashlib, time, csv, gc
from types import SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
R=Path(os.environ["AIGIS_ROOT"])
os.environ["AIGIS_ROOT"]=str(R)
N=R/HERE.parent.name/"results/clean100"
M=R/"phase20_2026-12-28/mixed/partial_a/D/old"
P=HERE.parents[1]/"phase20_2026-12-28/mixed"
PANEL=HERE.parents[1]/"phase17_2026-12-20/fda/share/panel17.py"
C=R/"phase13_2026-12-18/competition/outputs/hcb"
O=R/"phase16_2026-12-20/fda"
T=R/"phase17_2026-12-20/fda"
D17=T/"locked"
sys.path[:0]=[str(N.parent/"held/_deps"),str(P)]
import numpy as np
import lightgbm as lg
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits
import profiles20 as prior
from profiles20 import sha, h, get, js, save, tab, read, log

assert lg.__version__=="4.6.0"
assert sha(P/"profiles20.py")=="f96897f2b5dbb3e189d76c9a5e1a310b84b0d8ca11d18b82029fe5ee5cb9d746"
assert sha(P/"read20.py")=="d14a9ba31491ed23888d50492740a5816bc2f2f5a444a7384c27089b553fdf08"
assert sha(PANEL)==prior.PANEL
assert sha(M/"issued.json")=="078d2262d6a40c04aac4d9a855a3088af2c1b7cf1e734f5d0a04801a39290e2b"
ISSUE=get(M/"issued.json")
assert not ISSUE["reads_application_labels"]
THREADS=min(3,int(os.getenv("MIX_THREADS","3")))
FIT="fit"
APPLY="apply"

def signed(*scripts):
    return {name:sha(HERE/name) for name in ("core22.py","PROTOCOL.md")+scripts}

def source(stage):
    assert stage in (FIT,APPLY)
    a=prior.source("D","old",stage)
    assert a.n==(13824 if stage==FIT else 100)
    assert a.ref.shape==((848253 if stage==FIT else 862077),8336)
    assert a.ref.nnz==(1639867-(26487 if stage==FIT else 0))
    assert all(ISSUE["training_inputs"][key]==v for key,v in a.paths.items())
    assert np.all(np.diff(np.sort(a.ids,1),axis=1)>0)
    assert a.order.shape==(a.n,10)
    fn="held.npz" if stage==FIT else "apply.npz"
    assert sha(M/fn)==ISSUE["results"][fn]
    a.paths[(M/fn).relative_to(R).as_posix()]=sha(M/fn)
    old=read(M/fn,"original","diagonal_free")
    if stage==FIT:
        assert a.total.sum()==26487 and np.unique(a.groups).size==5177
        assert np.array_equal(np.unique(a.fold),np.arange(4))
        # Prior partial sorting can choose another rare target where all three
        # scores tie at the anchored tenth boundary. Restore only documented
        # archival ties, then require full exact replay of the locked policy.
        changed=np.nonzero(a.order!=old["original"])
        first,display=prior.pp.committee(a.raw)
        for i,j in zip(*changed,strict=True):
            new,prior_slot=a.order[i,j],old["original"][i,j]
            slots=np.array([new,prior_slot])
            assert j==9 and np.array_equal(a.rare[i,slots],np.array([True,False]))
            assert (a.freq[a.ids[i,slots]]<=70).all()
            assert first[i,new]==first[i,prior_slot]==np.sort(first[i])[-10]
            assert display[i,new]==display[i,prior_slot]
            for name in ("count","gain","plainrank"):
                assert a.raw[name][i,new]==a.raw[name][i,prior_slot]
            a.rare[i,slots]=[False,True]
        assert len(changed[0])<=1
        a.order=prior.pp.ranked(a.gate,a.display,a.rare)
        np.testing.assert_array_equal(a.order,old["original"])
        a.diag=old["diagonal_free"]
    else:
        assert a.y is None and a.total is None and a.groups is None and a.fold is None
        labels=a.axis[a.ids]
        np.testing.assert_array_equal(labels[np.arange(a.n)[:,None],a.order],old["original"])
        mapping=(old["diagonal_free"][:,:,None]==labels[:,None,:])
        assert np.all(mapping.sum(2)==1)
        a.diag=np.argmax(mapping,axis=2)
    assert a.diag.shape==a.order.shape and np.all(np.diff(np.sort(a.diag,1),1,1)>0)
    return a

def rows(name):
    with Path(name).open(encoding="utf8")as stream:
        return list(csv.DictReader(stream,delimiter="\t"))

if __name__=="__main__":
    for stage in (FIT,APPLY):
        a=source(stage)
        log(stage,a.n,a.ref.shape,a.ref.nnz,len(a.paths))
