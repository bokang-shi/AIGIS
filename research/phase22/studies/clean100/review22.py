"""Review the signed public clean-100 forecasts only. Reserved studies excluded."""
from core22 import *
from issue22 import DESIGN,ROOT,PATCH
from scipy.stats import binomtest
from argparse import ArgumentParser
import read20

PHASE20="e8e0a0d049f4ae4f97070badf4fb308bca5a7a447b4484984a182fa33a0f1e98"
REPORT=M.parent.parent/"report"
METRICS=("tp","hit1","hit","precision","recall","map","mrr")
DISPLAY=("records","hit1","hit10","precision","recall","map10","mrr")
SCALE=np.array([100,1,1,1,1,1,1])
PPB="PPB3_retrained"

def validate(title):
    directory=N/"decisions"/title
    lock=directory/"lock.json"
    card=get(lock)
    assert card["signed_application"] and not card["uses_application_labels"]
    assert card["program"]==signed(*DESIGN,"issue22.py")
    for name,digest in card["sources"].items():
        proof=PATCH/(name+".json")
        assert sha(proof)==digest
        rec=get(proof)
        assert sha(proof.with_suffix(".npz"))==rec["packet"] and not rec["uses_application_labels"]
        for k,q in rec["inputs"].items():
            assert "/approval/" not in k and "/wide/" not in k and sha(R/k)==q
    for name,digest in card["forecasters"].items():
        source=ROOT/name
        assert sha(source)==digest
        proof=get(source)
        assert not proof["application_outcomes_read"] and proof["settings"]["inputs"]==card["sources"]
        assert sha(source.with_suffix(".txt"))==proof["model"]
        assert sha(source.with_suffix(".npz"))==proof["output"]
    for name,digest in card["files"].items():
        assert sha(directory/name)==digest
    forecasts=read(directory/"forecast.npz")
    assert len(forecasts)==29 and all(z.shape==(100,10) for z in forecasts.values())
    assert all(k in forecasts for k in (card["primary"]["primary"],card["primary"]["development_selected"]))
    log("input lock",title,sha(lock),len(forecasts))
    return card,forecasts,sha(lock)

def opening():
    assert sha(REPORT/"signed.json")==PHASE20
    pins=get(REPORT/"signed.json")
    for k in ("sources.json","metrics.tsv","comparisons.tsv"):
        assert sha(REPORT/k)==pins[k]
    expected=get(REPORT/"sources.json")["receipts"]["clean100"]
    assert sha(D17/"judged.json")==read20.CLOSE
    ledger=get(D17/"judged.json")
    assert ledger["predictions"]==prior.PUBLIC
    archive=D17/"per_query.npz"
    assert sha(archive)==ledger["per_query"]
    truth,digest=read20.legacy("clean100",100)
    argv=sys.argv
    try:
        sys.argv=["review22.py",sys.executable]
        groups=read20.groups("clean100",100)
    finally:
        sys.argv=argv
    m,spread=read20.bootstrap(groups)
    assert expected==dict(truth=digest,scaffolds=h(groups),clusters=spread.shape[0],n=100)
    assert m.shape==(6000,85) and spread.shape==(85,100)
    assert sum(map(len,truth))==1051
    with np.load(archive)as z:
        observed={name:np.column_stack([z[f"clean100_main_{name}_{k}"]for k in METRICS])for name in (PPB,"XVII_matched")}
    return truth,m,spread,observed,dict(source=expected,judgment=read20.CLOSE,forecast=prior.PUBLIC,
        phase20=PHASE20,comparator=ledger["per_query"],reader20=sha(P/"read20.py"))

def verify_history(table,pairs):
    historical={r["method"]:r for r in rows(REPORT/"metrics.tsv")if r["panel"]=="clean100"and r["mode"]=="old"}
    archived={r["metric"]:r for r in rows(REPORT/"comparisons.tsv")if r["panel"]=="clean100"and r["mode"]=="old"
              and r["method"]=="diagonal_free" and r["base"]==PPB}
    for method,earlier in ((PPB,PPB),("phase17","original"),("phase20","diagonal_free")):
        ref=historical[earlier]
        assert ref["regime"]=="matched" and ref["n"]=="100"
        np.testing.assert_allclose(table[method].mean(0)*SCALE,[float(ref[k])for k in METRICS],atol=1.e-12)
    for k,key in enumerate(DISPLAY):
        item=next(e for e in pairs if e["method"]=="phase20"and e["base"]==PPB and e["metric"]==key)
        ref=archived[METRICS[k]]
        np.testing.assert_allclose([item[r]for r in ("delta","low","high")],
                                   [float(ref[r])for r in ("delta","low","high")],atol=1.e-10)
    assert int(table[PPB][:,1].sum())==int(table["phase20"][:,1].sum())==51

def inspect(title,prepared,opened):
    card,forecasts,digest=prepared
    target=N/"public"/title;target.mkdir(exist_ok=True,parents=True)
    assert not (target/"manifest.json").exists()
    truth,m,spread,earlier,sources=opened
    table={PPB:earlier[PPB]}
    for name,pred in forecasts.items():
        values=read20.metric(pred,truth)
        table[name]=np.column_stack([values[k]for k in METRICS])
    np.testing.assert_allclose(table["phase17"],earlier["XVII_matched"],atol=1.e-12,rtol=1.e-12)
    first=card["primary"]["primary"]
    winner=card["primary"]["development_selected"]
    stats=[];pairs=[]
    for name,matrix in table.items():
        point=matrix.mean(0)*SCALE
        entry=dict(method=name,primary=int(name==first),development_selected=int(name==winner),
                  n=100,groups=85,annotations=1051,**dict(zip(DISPLAY,point)))
        stats.append(entry)
        if name==PPB:
            continue
        contrasts=[PPB,"phase17","phase20"]
        if name.startswith("projected_mean_"):
            contrasts.extend(name.replace("projected",k)for k in ("core","ligand","reassigned"))
        if name.startswith("projected_") and not name.startswith("projected_mean_"):
            contrasts.append("projected_mean_"+name.split("_")[-1])
        if name.startswith("contrast_"):
            contrasts.append(name.replace("contrast_","historical_"))
        if name.startswith("set_raw_"):
            contrasts.append(name.replace("set_raw_","point_raw_"))
        if name.startswith("breadth_raw_"):
            contrasts.append(name.replace("breadth_raw_","set_raw_"))
        if name.startswith(("breadth_mild_","breadth_flat_","breadth_large_")):
            contrasts.extend(["breadth_raw_"+name.split("_")[-1],"set_raw_"+name.split("_")[-1]])
        for base in contrasts:
            if base==name:
                continue
            diff=matrix-table[base]
            interval=np.quantile((m@(spread@diff))*SCALE,[.025,.975],axis=0)
            for k,metric in enumerate(DISPLAY):
                favourable=int((diff[:,k]>0).sum())
                adverse=int((diff[:,k]<0).sum())
                p=""
                if metric=="hit1":
                    p=1. if not favourable+adverse else binomtest(favourable,favourable+adverse).pvalue
                pairs.append(dict(method=name,base=base,metric=metric,delta=SCALE[k]*diff[:,k].mean(),
                    low=interval[0,k],high=interval[1,k],favourable=favourable,unfavourable=adverse,
                    unchanged=100-(favourable+adverse),individual_exact_p=p))
    verify_history(table,pairs)
    tab(target/"metrics.tsv",stats)
    tab(target/"paired.tsv",pairs)
    from shutil import copyfile
    for file in ("development.tsv","selection.tsv","coverage.tsv","breadth.tsv","models.tsv"):
        if file not in card["files"]:
            continue
        src=N/"decisions"/title/file
        copyfile(src,target/file)
        assert sha(target/file)==card["files"][file]
    js(target/"manifest.json",dict(edition=title,comparison="R07629",protocol=sha(HERE/"PROTOCOL.md"),
        additional_designs={k:v for k,v in card["program"].items()if k.endswith(".md")},
        lock=digest,reader=sha(HERE/"review22.py"),labels=sources,choices=card["primary"],
        conditions="Previously examined public mixed catalogue. All 1,270 query parents excluded from D core training. Same records and target budget as PPB3 refit. Models and compute differ.",
        estimates="One hundred drugs, 85 scaffold groups. AP denominator is all known records. Hit1 and Hit10 are rates. Records are totals.",
        inference="Paired 6,000-draw scaffold reweighting, seed 17939. Exact first-hit discordance uses individual drugs as a descriptive secondary check. No simultaneous correction or refit variance.",
        development="Four original development blocks, 5,177 groups. d_* columns relative to XVII. Cluster linearised intervals condition on learned models. Reuse of historical supervision.",
        outputs={p.name:sha(p)for p in target.glob("*.tsv")}))
    log("verified",sha(target/"manifest.json"))
    for row in sorted(stats,key=lambda r:(-r["hit1"],-r["map10"])):
        log(row["method"],row["primary"],row["development_selected"],int(row["records"]),round(row["hit1"],5),
            round(row["hit10"],5),round(row["map10"],6))
if __name__=="__main__":
    raise SystemExit("Use joint_grade22.py to validate every family before reading public outcomes.")
