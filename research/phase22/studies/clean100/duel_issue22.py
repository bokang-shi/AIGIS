"""Freeze target-comparison forecasts and preserve original and diagonal admissions."""
from duel_fit22 import *
import issue22 as first_study

PRIMARY="contrast_average_order"
LEDGER=PROGRAM+("duel_issue22.py","issue22.py")

def odds(a,variant,seeds,panel,pins):
    assert panel in PANELS
    roles=ROLES[:-1] if a.stage==FIT else (-1,)
    margin=np.zeros((a.n,SIZE),"d")
    fingerprints={name.name:sha(name)for name in FIELDS.glob("*.json")}
    for loss in HEADS:
        for seed in seeds:
            sample=np.full_like(margin,np.nan)
            for role in roles:
                name=f"{variant}_{loss}_r{role}_s{seed}"
                receipt=FITS/(name+".json");meta=get(receipt)
                cfg=meta["settings"]
                assert cfg["variant"]==variant and cfg["head"]==loss and cfg["role"]==role
                assert cfg["seed"]==seed and cfg["iterations"]==ROUNDS
                assert cfg["source"]==signed(*PROGRAM) and cfg["parents"]==fingerprints
                assert sha(receipt.with_suffix(".txt"))==meta["model"]
                data=receipt.with_suffix(".npz")
                assert sha(data)==meta["pred"] and not meta["uses_application_outcomes"]
                z=read(data,"query",panel)
                idx=z["query"]
                np.testing.assert_array_equal(idx,np.arange(a.n)if a.stage==APPLY else np.flatnonzero(a.fold==role))
                assert np.isnan(sample[idx]).all()
                sample[idx]=z[panel]
                pins[receipt.name]=sha(receipt)
            assert np.isfinite(sample).all()
            margin+=sample/(len(HEADS)*len(seeds))
    x=np.full((a.n,SIDE,SIDE),.5)
    x[:,U,V]=expit(margin)
    x[:,V,U]=expit(-margin)
    np.testing.assert_allclose(x+x.transpose(0,2,1),1.,atol=1.e-14)
    return x

def slate(a,seeds,pins):
    q=np.arange(a.n)
    out={"phase17":a.order,"phase20":a.diag}
    for which,top,label in (("original",a.order,"order"),("diagonal",a.diag,"diagonal")):
        average={}
        for variant in SETTINGS:
            win=odds(a,variant,seeds,which,pins)
            score=(win.sum(2)-.5)/(SIDE-1)
            average[variant]=score
            np.testing.assert_allclose(score.mean(1),.5,atol=1.e-14)
            win[q[:,None],np.arange(SIDE),np.arange(SIDE)]=1.
            floor=win.min(2)
            champion=score.argmax(1)
            accept=(champion>0)&(win[q,champion,0]>=.6)
            position=np.zeros_like(score)
            position[q[accept],champion[accept]]=1.
            for method,values in (("average",score),("minimum",floor),("promote",position)):
                rank=np.argsort(-values,kind="stable",axis=1)
                order=np.take_along_axis(top,rank,axis=1)
                if method=="promote":
                    assert np.all(order[~accept]==top[~accept])
                    assert np.all(order[accept,0]==top[q[accept],champion[accept]])
                out[variant+"_"+method+"_"+label]=order
        val=.5*(average["historical"]+average["contrast"])
        out["average_both_"+label]=np.take_along_axis(top,np.argsort(-val,1,kind="stable"),axis=1)
    assert len(out)==16
    for tag,orders in out.items():
        original=a.diag if tag=="phase20"or tag.endswith("_diagonal")else a.order
        np.testing.assert_array_equal(np.sort(orders,1),np.sort(original,1))
    return out

def issue(seeds,seal,version):
    assert set(seeds)<=set(SEEDS) and len(seeds)==len(set(seeds))
    target=N/"decisions"/version
    target.mkdir(exist_ok=True,parents=True)
    assert not (target/"lock.json").exists()
    a=source(FIT)
    models={}
    orders=slate(a,seeds,models)
    first_study.PRIMARY=PRIMARY
    choice=first_study.dev(a,orders,target)
    assert choice["primary"]==PRIMARY
    save(target/"oof.npz",**orders)
    products=["oof.npz","development.tsv","selection.tsv"]
    if seal:
        assert tuple(seeds)==SEEDS
        b=source(APPLY)
        applied=slate(b,seeds,models)
        labels={k:b.axis[b.ids[np.arange(b.n)[:,None],s]]for k,s in applied.items()}
        compare=read(M/"apply.npz","original","diagonal_free")
        np.testing.assert_array_equal(labels["phase17"],compare["original"])
        np.testing.assert_array_equal(labels["phase20"],compare["diagonal_free"])
        save(target/"forecast.npz",**labels)
        products.append("forecast.npz")
    assert len(models)==len(SETTINGS)*len(HEADS)*len(seeds)*(5 if seal else 4)
    rec=dict(stage=version,program=signed(*LEDGER),sources={p.name:sha(p)for p in FIELDS.glob("*.json")},
        forecasters=models,files={p:sha(target/p)for p in products},seeds=seeds,primary=choice,
        signed_application=seal,uses_application_labels=False,training="D core same 10 pairs, conditional comparisons")
    path=target/("lock.json"if seal else "pilot.json")
    js(path,rec)
    log("signed"if seal else "development",sha(path))

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--version",required=True)
    p.add_argument("--seal",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    cfg=p.parse_args()
    with threadpool_limits(1):
        issue(cfg.seeds,cfg.seal,cfg.version)
