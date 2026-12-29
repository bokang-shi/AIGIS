"""Select on D training folds and sign the forecasts before public grading."""
from core22 import *
from local22 import PATCH
from fit22 import FEATURES,LOSSES,ROOT,SEEDS,DESIGN,ROLES,STEPS
from argparse import ArgumentParser

PRIMARY="projected_mean_order"
FIELDS=("hit1","hit10","map","mrr","recall","precision","tp")

def predictions(a,case,loss,seeds,stage,pins):
    out=np.zeros((a.n,64),"d")
    roles=ROLES[:-1] if stage==FIT else (-1,)
    checks={key:sha(PATCH/(key+".json"))for key in (FIT,APPLY)}
    for seed in seeds:
        model=np.full_like(out,np.nan)
        for role in roles:
            stem=f"{case}_{loss}_s{seed}_r{role}"
            receipt=ROOT/(stem+".json")
            meta=get(receipt);cfg=meta["settings"]
            assert cfg["program"]==signed(*DESIGN)
            assert cfg["feature"]==case and cfg["loss"]==loss and cfg["seed"]==seed and cfg["role"]==role
            assert cfg["inputs"]==checks and meta["full_trees"]==STEPS[loss]
            assert not meta["application_outcomes_read"]
            packet=receipt.with_suffix(".npz")
            assert sha(receipt.with_suffix(".txt"))==meta["model"] and sha(packet)==meta["output"]
            z=read(packet,"index","pred")
            ix=z["index"]
            np.testing.assert_array_equal(ix,np.flatnonzero(a.fold==role) if stage==FIT else np.arange(a.n))
            assert np.isnan(model[ix]).all() and h(z["pred"])==meta["raw_hash"]
            model[ix]=z["pred"]
            pins[receipt.name]=sha(receipt)
        assert np.isfinite(model).all()
        out+=model/len(seeds)
    return prior.pp.centre(out)

def scores(a,seeds,pins):
    results={}
    for case in FEATURES:
        logits=[predictions(a,case,loss,seeds,a.stage,pins)for loss in LOSSES]
        results[case+"_mean"]=np.mean(logits,axis=0)
        if case=="projected":
            results.update({case+"_"+loss:x for loss,x in zip(LOSSES,logits,strict=True)})
    results["joined"]=.5*(results["ligand_mean"]+results["projected_mean"])
    results["conservative"]=.5*(prior.pp.centre(a.display)+results["projected_mean"])
    assert all(x.shape==(a.n,64) and np.isfinite(x).all()for x in results.values())
    return results

def policies(a,models):
    out={"phase17":a.order,"phase20":a.diag}
    q=np.arange(a.n)[:,None]
    for key,score in models.items():
        for method,order in (("order",a.order),("diagonal",a.diag)):
            ix=np.argsort(-score[q,order],kind="stable",axis=1)
            result=np.take_along_axis(order,ix,axis=1)
            np.testing.assert_array_equal(np.sort(order,1),np.sort(result,1))
            out[key+"_"+method]=result
        out[key+"_free"]=np.argsort(-score,kind="stable",axis=1)[:,:10]
    assert len(out)==29 and PRIMARY in out
    for key,order in out.items():
        assert order.shape==(a.n,10)
        assert np.all(np.diff(np.sort(order,1),1,1)>0)
    return out

def stats(a,order):
    assert a.stage==FIT
    q=np.arange(a.n)[:,None]
    true=a.y[q,order].astype("d")
    hits=true.sum(1)
    return dict(hit1=true[:,0],hit10=(hits>0).astype("d"),
        map=(true*np.cumsum(true,axis=1)/np.arange(1,11)).sum(1)/a.total,
        mrr=(hits>0)/(1.+np.argmax(true,axis=1)),recall=hits/a.total,precision=hits/10,tp=hits)

def effect(g,delta):
    groups,ix=np.unique(g,return_inverse=True)
    z=np.bincount(ix.ravel(),delta-delta.mean())
    v=np.linalg.norm(z)/len(g)*np.sqrt(len(groups)/(len(groups)-1))
    return delta.mean()-1.96*v,delta.mean()+1.96*v

def dev(a,rules,target):
    assert a.stage==FIT
    points={};block=[]
    metrics={name:stats(a,order)for name,order in rules.items()}
    original=metrics["phase17"]
    assert int(original["hit1"].sum())==11335 and int(original["tp"].sum())==22555
    assert int(metrics["phase20"]["hit1"].sum()-original["hit1"].sum())==-12
    slices={"all":np.arange(a.n),"broad":np.flatnonzero(a.total>=5),
            **{"fold"+str(i):np.flatnonzero(a.fold==i)for i in range(4)}}
    for key,ix in slices.items():
        points[key]={}
        for name,summary in metrics.items():
            item=dict(group=key,method=name,n=len(ix),groups=len(np.unique(a.groups[ix])),
                      first=int(summary["hit1"][ix].sum()),records=int(summary["tp"][ix].sum()),
                      changed_leader=np.count_nonzero(rules[name][ix,0]!=a.order[ix,0]))
            for m in FIELDS:
                delta=summary[m][ix]-original[m][ix]
                item[m]=float(summary[m][ix].mean())
                item["d_"+m]=float(delta.mean())
                if m in ("hit1","map","tp"):
                    lo,hi=effect(a.groups[ix],delta)
                    item[m+"_lo"]=lo;item[m+"_hi"]=hi
                if m=="hit1":
                    item["first_gain"]=int((delta>0).sum())
                    item["first_loss"]=int((delta<0).sum())
            block.append(item);points[key][name]=item
    tab(target/"development.tsv",block)
    shortlist=[]
    for name,point in points["all"].items():
        group=points["broad"][name]
        approved=point["d_hit1"]>=0 and group["d_hit1"]>=0 and point["d_map"]>=-.0005
        merit=(point["d_hit1"]+group["d_hit1"])*.5
        shortlist.append(dict(method=name,eligible=bool(approved),merit=merit,
            all_wins=point["first_gain"]-point["first_loss"],
            broad_wins=group["first_gain"]-group["first_loss"],map10=point["map"],
            phase17_ap_delta=point["d_map"],folds_first_ge0=sum(int(points["fold"+str(i)][name]["d_hit1"]>=0)for i in range(4))))
    shortlist=sorted(shortlist,key=lambda row:(not row["eligible"],-row["merit"],-row["map10"],row["method"]))
    tab(target/"selection.tsv",shortlist)
    design=dict(primary=PRIMARY,development_selected=shortlist[0]["method"],
        candidate_definitions=len(shortlist),eligible=sum(int(r["eligible"])for r in shortlist),labels=False)
    assert shortlist[0]["eligible"]
    for row in shortlist:
        log("selection",row["method"],row["all_wins"],row["broad_wins"],round(row["phase17_ap_delta"],6),row["eligible"])
    log("choice",design)
    return design

def issue(seeds,seal,version):
    assert set(seeds)<=set(SEEDS) and len(set(seeds))==len(seeds)
    folder=N/"decisions"/version
    folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/"lock.json").exists()
    checks={key:sha(PATCH/(key+".json"))for key in (FIT,APPLY)}
    a=source(FIT)
    pins={}
    methods=policies(a,scores(a,seeds,pins))
    choice=dev(a,methods,folder)
    save(folder/"oof.npz",**methods)
    products=["oof.npz","development.tsv","selection.tsv"]
    assert len(pins)==len(FEATURES)*len(LOSSES)*len(seeds)*4
    if seal:
        del methods
        b=source(APPLY)
        applied=policies(b,scores(b,seeds,pins))
        rows={key:b.axis[b.ids[np.arange(b.n)[:,None],val]]for key,val in applied.items()}
        compare=read(M/"apply.npz","original","diagonal_free")
        np.testing.assert_array_equal(rows["phase17"],compare["original"])
        np.testing.assert_array_equal(rows["phase20"],compare["diagonal_free"])
        assert len(pins)==len(FEATURES)*len(LOSSES)*len(seeds)*5
        save(folder/"forecast.npz",**rows)
        products.append("forecast.npz")
    card=dict(stage=version,program=signed(*DESIGN,"issue22.py"),sources=checks,forecasters=pins,
         files={k:sha(folder/k)for k in products},seeds=seeds,primary=choice,
         signed_application=seal,uses_application_labels=False,learning="D training development partitions only")
    file=folder/("lock.json"if seal else "pilot.json")
    js(file,card)
    log("sealed" if seal else "training only",sha(file))

if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--version",required=True)
    cli.add_argument("--seal",action="store_true")
    cli.add_argument("--seeds",type=int,nargs="+",default=SEEDS[:1])
    cfg=cli.parse_args()
    with threadpool_limits(1):
        issue(cfg.seeds,cfg.seal,cfg.version)
