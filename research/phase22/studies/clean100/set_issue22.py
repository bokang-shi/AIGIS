"""Read only already-fitted grouped outcomes and score unconditional application inputs."""
from core22 import *
from set_packet22 import INPUT,WIDTH
import issue22 as first_study

ARCH=("point","set","breadth")
SEEDS=(18061,35911,75553)
ROLES=(0,1,2,3,4)
NAMES=("raw","mild","flat","large")
ROOT=N/"breadthB/models"
PRIMARY="breadth_mild_order"
SPEC=("BREADTH.md","candidate_set22.py","local22.py","set_packet22.py","issue22.py","set_issue22.py")
EDITION="reporting"

def audit():
    packet=get(INPUT/"packet.json")
    assert packet["packet"]==sha(INPUT/"packet.npz")
    assert not packet["reads_application_labels"] and not packet["writes_application_labels"]
    assert not packet["selected_from_historical_scores"] and not packet["uses_external_assays"]
    assert packet["program"]==signed("set_packet22.py","BREADTH.md","local22.py")
    audit=get(ROOT/"audit.json")
    assert audit["signature"]==dict(packet=packet["packet"],program=sha(HERE/"candidate_set22.py"))
    assert audit["learners"]==len(SEEDS)*len(ROLES)*len(ARCH)==len(audit["receipts"])
    for key,record in audit["receipts"].items():
        path=ROOT/key
        assert sha(path)==record["card"] and sha(path.with_suffix(".npz"))==record["prediction"]
        x=get(path)
        assert x["fit"]["signature"]==audit["signature"]
        assert x["model"]==record["archive"] and x["predictions"]==record["prediction"]
        assert x["fit"]["steps"]==[10,15,20] and not x["fit"]["application_labels"]
        if path.with_suffix(".pt").exists():
            assert sha(path.with_suffix(".pt"))==record["archive"]
    return {"packet":sha(INPUT/"packet.json"),"forecasts":sha(ROOT/"audit.json")}

def predict(a):
    models={};regimes=[];details=[]
    roles=ROLES[-1:] if a.stage==APPLY else ROLES[:-1]
    for arch in ARCH:
        K=4 if arch=="breadth"else 1
        samples=[]
        for seed in SEEDS:
            result=np.full((a.n,WIDTH,K),np.nan)
            posterior=np.full((a.n,3),np.nan) if arch=="breadth"else None
            for role in roles:
                file=ROOT/f"{arch}_s{seed}_r{role}.json"
                meta=get(file)
                cfg=meta["fit"]
                assert cfg["seed"]==seed and cfg["role"]==role and cfg["kind"]==arch
                assert meta["columns"]==list(NAMES[:K])
                z=read(file.with_suffix(".npz"),"score","index","regime")
                ix=z["index"]
                np.testing.assert_array_equal(ix,np.arange(a.n) if role==4 else np.flatnonzero(a.fold==role))
                assert np.isnan(result[ix]).all()
                result[ix]=z["score"]
                if posterior is not None:
                    posterior[ix]=z["regime"]
                details.append(dict(stage=a.stage,model=arch,seed=seed,role=role,train=cfg["train"],n=cfg["apply"],
                    one=cfg["group_counts"][0],two_to_four=cfg["group_counts"][1],five_plus=cfg["group_counts"][2],
                    parameters=meta["parameters"],first_loss=meta["train_losses"][0],final_loss=meta["train_losses"][-1],
                    weight=meta["model"],forecast=meta["predictions"]))
            assert np.isfinite(result).all() and (result>=0).all() and (result<=1).all()
            samples.append(result)
            if posterior is not None:
                np.testing.assert_allclose(posterior.sum(1),1.,atol=2.e-6)
                regimes.append(posterior)
        mean=np.mean(samples,0)
        for j in range(K):
            models[arch+"_"+NAMES[j]]=mean[:,:,j]
    assert len(models)==6
    return models,np.mean(regimes,axis=0),details

def choices(a,score):
    out={"phase17":a.order,"phase20":a.diag}
    for key,x in score.items():
        z=np.log(np.clip(x,1.e-6,1.-1.e-6))-np.log1p(-np.clip(x,1.e-6,1.-1.e-6))
        out[key+"_free"]=np.argsort(-z,axis=1,kind="stable")[:,:10]
        net=prior.pp.centre(z)
        regular=prior.pp.centre(a.display[:,:WIDTH])
        for tag,slots,method in (("order",a.order,net),("diagonal",a.diag,net),
                                 ("conservative",a.order,.5*(net+regular))):
            valid=slots<WIDTH
            aligned=np.full(slots.shape,-np.inf)
            row,col=np.nonzero(valid)
            aligned[row,col]=method[row,slots[row,col]]
            ranked=np.argsort(-aligned,axis=1,kind="stable")
            ordinal=np.cumsum(valid,1)-1
            order=slots.copy()
            order[row,col]=slots[row,ranked[row,ordinal[row,col]]]
            np.testing.assert_array_equal(np.sort(slots,1),np.sort(order,1))
            assert np.array_equal(order[~valid],slots[~valid])
            out[key+"_"+tag]=order
    assert len(out)==26
    return out

def conditions(a,z):
    from sklearn.metrics import roc_auc_score,average_precision_score
    true=(a.total>1).astype(int)+(a.total>=5).astype(int)
    out=[]
    for role in ("pooled",0,1,2,3):
        idx=np.arange(a.n)if role=="pooled"else np.flatnonzero(a.fold==role)
        for j,tag in enumerate(("one","two_to_four","five_plus")):
            y=(true[idx]==j).astype(float)
            p=z[idx,j]
            out.append(dict(role=role,condition=tag,n=len(idx),positives=int(y.sum()),
                observed=y.mean(),estimate=p.mean(),auc=roc_auc_score(y,p),ap=average_precision_score(y,p),
                brier=np.mean((p-y)**2)))
    return out

def support(a):
    return [dict(panel=key,stage=a.stage,n=a.n,budget=10,slots=a.n*10,covered=int((o<WIDTH).sum()),
        full_sets=int((o<WIDTH).all(1).sum()),covered_first=int((o[:,0]<WIDTH).sum()))
        for key,o in (("phase17",a.order),("phase20",a.diag))]

def run():
    folder=N/"decisions"/EDITION
    folder.mkdir(exist_ok=True,parents=True)
    lock=folder/"lock.json"
    assert not lock.exists()
    signatures=audit()
    a,b=source(FIT),source(APPLY)
    train,labels,data=predict(a)
    reg=choices(a,train)
    first_study.PRIMARY=PRIMARY
    policy=first_study.dev(a,reg,folder)
    tab(folder/"breadth.tsv",conditions(a,labels))
    tab(folder/"coverage.tsv",support(a)+support(b))
    save(folder/"oof.npz",**reg)
    pub,_,full=predict(b)
    tab(folder/"models.tsv",data+full)
    applied=choices(b,pub)
    assert set(applied)==set(reg)
    raw={name:b.axis[b.ids[np.arange(b.n)[:,None],v]]for name,v in applied.items()}
    np.testing.assert_array_equal(raw["phase17"],read(M/"apply.npz","original")["original"])
    np.testing.assert_array_equal(raw["phase20"],read(M/"apply.npz","diagonal_free")["diagonal_free"])
    save(folder/"forecast.npz",**raw)
    files=["oof.npz","forecast.npz","breadth.tsv","coverage.tsv","development.tsv","selection.tsv","models.tsv"]
    js(lock,dict(stage=EDITION,program=signed(*SPEC),sources=signatures,files={f:sha(folder/f)for f in files},
        seeds=list(SEEDS),primary=policy,signed_application=True,uses_application_labels=False,
        learning="D fixed reference retrieval features. Four original chemical-series groups and one all-data fit."))
    log("signed neural policy",sha(lock))

if __name__=="__main__":
    with threadpool_limits(1):run()
