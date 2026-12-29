"""Build a D-core input with no public outcome, molecular identifiers or old rank scores."""
from core22 import *
from local22 import register

WIDTH=24
SCHEMA="208061c5c4bdd5bb3dc532fccbcf14955bb9bae30d2fab2e3cd8cfe0bf3a2030"
INPUT=N/"breadth"
FEATURES=340
def build(stage):
    a=source(stage)
    folder=O/"proposals/catZ/D"/stage
    assert register(a.paths,folder/"columns.json")==SCHEMA
    register(a.paths,folder/"schema.json")
    columns=get(folder/"columns.json")
    schema=get(folder/"schema.json")
    assert len(columns)==FEATURES and schema["names"]==columns and schema["t"]==8336 and schema["n"]==a.n
    tensor=np.empty((a.n,WIDTH,FEATURES),dtype="f2")
    error=0.;size=0
    for lo in range(0,a.n,256):
        file=folder/f"{lo:06d}.npz"
        register(a.paths,file)
        z=read(file,"loc","x","spectrum")
        block=z["x"]
        slot=slice(lo,lo+len(block))
        assert block.shape==(len(a.ids[slot]),64,FEATURES)
        np.testing.assert_array_equal(z["loc"],a.ids[slot])
        # The historical pre-head vote, before any posterior or rank learner.
        vote=block[:,:,columns.index("spectrum_vote")]
        assert np.all(np.diff(vote,axis=1)<=1.e-9)
        membership=np.any(np.sort(z["spectrum"],1)!=np.sort(z["loc"][:,:10],1),axis=1)
        assert np.all(vote[membership,9]==vote[membership,10])
        for row in np.flatnonzero(membership):
            must=z["loc"][row,vote[row]>vote[row,9]]
            assert np.all(np.isin(must,z["spectrum"][row]))
        needed=block[:,:WIDTH]
        assert np.isfinite(needed).all()
        transformed=np.arcsinh(needed)
        tensor[slot]=transformed
        rel=np.abs(transformed-tensor[slot].astype("f"))/np.maximum(np.abs(transformed),1.)
        error=max(error,float(rel.max()))
        size+=len(block)
    assert size==a.n and error<.00051 and np.isfinite(tensor).all()
    log("source",stage,a.n,"width",WIDTH,"fields",FEATURES,"maximum scaled error",error)
    meta=dict(paths=a.paths,dimensions=tensor.shape,max_relative_to_max_1=error,axis=h(a.ids[:,:WIDTH]))
    return tensor,a,meta

def prepare():
    INPUT.mkdir(exist_ok=True,parents=True)
    dest=INPUT/"packet.npz";note=INPUT/"packet.json"
    assert not note.exists()
    t,a,dev=build(FIT)
    cell,groups=np.unique(a.groups,return_inverse=True)
    groups=groups.ravel().astype("i4")
    assert len(cell)==5177
    assert len(np.unique(np.column_stack([groups,a.fold]),axis=0))==len(cell)
    assert a.total.sum()==26487 and int((a.total>=5).sum())==692
    target=a.y[:,:WIDTH].astype("i1")
    counts=a.total.astype("i4")
    folds=a.fold.copy()
    del a
    gc.collect()
    q,b,pub=build(APPLY)
    assert b.y is None and b.groups is None
    del b
    gc.collect()
    save(dest,fit=t,apply=q,fold=folds,group=groups,total=counts,y=target)
    sig=sha(dest)
    log("packet",sig,round(dest.stat().st_size/2**20,2))
    js(note,dict(packet=sig,program=signed("set_packet22.py","BREADTH.md","local22.py"),
        fit=dev,apply=pub,reads_application_labels=False,writes_application_labels=False,
        uses_external_assays=False,selected_from_historical_scores=False,views=FEATURES,candidates=WIDTH,
        uses_deterministic_D_nomination=True,encoding="asinh then binary16",
        feature_source=sha(HERE.parents[1]/"phase16_2026-12-20/fda/features16.py"),
        scope="D-old, mixed catalogue, one hundred historical probes, four development folds"))
    log("sealed",sha(note))
if __name__=="__main__":
    with threadpool_limits(1):
        prepare()
