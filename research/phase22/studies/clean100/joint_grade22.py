"""One common outcome read after all signed D-model applications."""
from core22 import *
import review22 as reader
import duel_issue22 as duel
import set_issue22 as network
from argparse import ArgumentParser

GEOMETRY="geometry"
CHALLENGE="duel"
BREADTH=network.EDITION
CHOICES=(GEOMETRY,CHALLENGE,BREADTH)
PPB=reader.PPB
SPEC=("review22.py","joint_grade22.py","READOUT.md")

def check_extra(title):
    base=N/"decisions"/title
    lock=base/"lock.json"
    meta=get(lock)
    assert not meta["uses_application_labels"] and meta["signed_application"]
    assert meta["stage"]==title
    assert meta["primary"]["labels"] is False
    if title==CHALLENGE:
        assert meta["program"]==signed(*duel.LEDGER)
        assert meta["primary"]["primary"]==duel.PRIMARY
        assert len(meta["forecasters"])==60 and len(meta["sources"])==4
        for name,digest in meta["sources"].items():
            card=duel.FIELDS/name
            assert sha(card)==digest and sha(card.with_suffix(".npz"))==get(card)["features"]
        for name,digest in meta["forecasters"].items():
            ref=duel.FITS/name
            assert sha(ref)==digest
            note=get(ref)
            assert not note["uses_application_outcomes"] and note["settings"]["parents"]==meta["sources"]
            assert sha(ref.with_suffix(".txt"))==note["model"]
            assert sha(ref.with_suffix(".npz"))==note["pred"]
        count=16
    else:
        assert title==BREADTH
        assert meta["program"]==signed(*network.SPEC)
        assert meta["primary"]["primary"]==network.PRIMARY
        assert network.audit()==meta["sources"]
        count=26
    for file,digest in meta["files"].items():
        assert sha(base/file)==digest
    forecasts=read(base/"forecast.npz")
    assert len(forecasts)==count
    return meta,forecasts,sha(lock)

def freeze():
    pending={GEOMETRY:reader.validate(GEOMETRY)}
    pending.update({t:check_extra(t)for t in (CHALLENGE,BREADTH)})
    primary=[]
    for key,(card,forecasts,digest) in pending.items():
        assert tuple(card["seeds"])==network.SEEDS
        assert card["primary"]["primary"] in forecasts
        primary.append(card["primary"])
        for name,x in forecasts.items():
            assert x.shape==(100,10)and all(len(set(row))==10 for row in x)
            if name in ("phase17","phase20"):
                np.testing.assert_array_equal(x,pending[GEOMETRY][1][name])
    note=dict(protocol=signed(*SPEC),individual_locks={k:v[-1]for k,v in pending.items()},definitions=primary,
              prior_aggregate="R07629",cases=100,submitted_labels_in_prediction=False)
    path=N/"decisions"/"combined.json"
    if path.exists():
        assert get(path)==note
    else:
        js(path,note)
    log("complete pre-outcome contract",sha(path))
    return pending

def cohort(design,opened):
    truth,m,expand,earlier,history=opened
    table={PPB:earlier[PPB]}
    origin={PPB:"refit"}
    rank={}
    prim=[];chosen=[]
    for title,(card,forecast,digest)in design.items():
        prim.append(card["primary"]["primary"])
        chosen.append(card["primary"]["development_selected"])
        for key,value in forecast.items():
            if key in rank:
                np.testing.assert_array_equal(value,rank[key])
                continue
            rank[key]=value
            met=reader.read20.metric(value,truth)
            table[key]=np.column_stack([met[x]for x in reader.METRICS])
            origin[key]="control"if key in ("phase17","phase20")else title
    assert len(table)==len(rank)+1==29+16+26-4+1
    baseline=source(APPLY)
    axis=baseline.axis
    codes=axis[baseline.ids]
    for name,y in rank.items():
        assert all(set(members)<=set(options)for members,options in zip(y,codes,strict=True))
    original=rank["phase17"]
    comparison=rank["phase20"]
    width=np.array([len(row)for row in truth])
    known=np.array([len(row.intersection(axis))for row in truth])
    assert width.sum()==1051 and np.minimum(10,width).sum()==456
    stage_counts={"true":width,"D_reference":known}
    for key,x in (("nominations_64",codes),("nominations_24",codes[:,:24]),
            ("phase17_ten",original),("phase20_ten",comparison),("phase17_first",original[:,:1]),
            ("phase20_first",comparison[:,:1])):
        stage_counts[key]=np.asarray([len(row.intersection(available))for row,available in zip(truth,x,strict=True)])
    assert np.all(stage_counts["D_reference"]>=stage_counts["nominations_64"])
    for name in ("phase17_ten","phase20_ten","nominations_24"):
        assert np.all(stage_counts["nominations_64"]>=stage_counts[name])
    assert stage_counts["phase17_first"].sum()==49 and stage_counts["phase20_first"].sum()==51
    neighbour=C/"clean100/near.npz"
    assert sha(neighbour)=="c56de4ce2cdc143411cfe626a91c5f23eb7f7dae0e2cc2d35439c59a87340772"
    proximity=read(neighbour,"sim")["sim"][:,0]
    masks={"all":np.ones(100,bool),"one":width==1,"two_to_four":(width>1)&(width<5),"five_plus":width>=5,
           "under_0.70":proximity<.70,"at_least_0.70":proximity>=.70}
    base=table[PPB][:,1]
    assert base.sum()==51
    effects=np.column_stack([v[:,1]-base for v in table.values()])
    draw=(m@(expand@effects))
    centred=draw-effects.mean(0)[None,:]
    radius=float(np.quantile(np.abs(centred).max(1),.95))
    lower,upper=np.quantile(draw,[.025,.975],axis=0)
    global_rows=[];breadth=[];members=[]
    policies=set()
    for j,(key,q)in enumerate(table.items()):
        d=effects[:,j]
        public=dict(family=origin[key],method=key,registered_family_primary=int(key in prim),
            selected_in_families=chosen.count(key))
        fav=int((d>0).sum());bad=int((d<0).sum())
        both=int(np.count_nonzero((q[:,1]>0)&(base>0)))
        neither=int(np.count_nonzero((q[:,1]==0)&(base==0)))
        sign=reader.binomtest(fav,fav+bad).pvalue if fav+bad else 1.
        changed=int(np.count_nonzero(rank[key][:,0]!=original[:,0]))if key in rank else ""
        global_rows.append(dict(**public,n=100,first=int(q[:,1].sum()),delta=d.mean(),
            low=lower[j],high=upper[j],simul_low=float(d.mean()-radius),simul_high=float(d.mean()+radius),
            recovered_only=fav,lost_only=bad,both=both,neither=neither,individual_sign_p=sign,changed_from_17=changed,
            records=int(round(q[:,0].sum())),hit10=q[:,2].mean(),precision=q[:,3].mean(),
            recall=q[:,4].mean(),map10=q[:,5].mean(),mrr=q[:,6].mean()))
        if key in rank:
            policies.add(tuple(rank[key][:,0]))
        for subgroup,idx in masks.items():
            assert np.any(idx)
            u=q[idx];g=base[idx];diff=d[idx]
            denom=m@(expand@idx.astype(float))
            usable=denom>0
            assert np.any(usable)
            delta=(m@(expand@(d*idx)))[usable]/denom[usable]
            lo,hi=np.quantile(delta,[.025,.975])
            breadth.append(dict(**public,group=subgroup,n=int(idx.sum()),annotations=int(width[idx].sum()),
                draws=int(usable.sum()),
                clusters=int(np.count_nonzero(expand@idx.astype(int))),first=int(u[:,1].sum()),
                PPB3=int(g.sum()),delta=float(diff.mean()),lo=lo,hi=hi,
                wins=int((diff>0).sum()),losses=int((diff<0).sum()),reports=int(u[:,0].sum()),
                hit10=u[:,2].mean(),recall=u[:,4].mean(),map10=u[:,5].mean(),mrr=u[:,6].mean()))
    for group,mask in masks.items():
        for name,found in stage_counts.items():
            members.append(dict(group=group,stage=name,n=int(mask.sum()),known=int(width[mask].sum()),
                reports=int(found[mask].sum()),hit1_ceiling=int(np.count_nonzero(found[mask])),
                max_at_ten=int(np.minimum(10,found[mask]).sum())))
    return global_rows,breadth,members,dict(radius=radius,policy_count=len(rank),nonidentical_leaders=len(policies),
        conditions="Previously examined public 100-drug D comparison with seven-network PPB3 refit. Core training only.",
        interpretation="Grouped development analyses. Percentile intervals are descriptive and conditional. Simultaneous errors are centred bootstrap maxima over these fixed policies only.",
        nominal_population=100,clusters=85,draws=6000,source_hashes=history)

def run(grade):
    design=freeze()
    if not grade:
        return
    opened=reader.opening()
    for title,z in design.items():
        dest=N/"public"/title
        if (dest/"manifest.json").exists():
            note=get(dest/"manifest.json")
            assert note["lock"]==z[2] and note["reader"]==sha(HERE/"review22.py")
            for k,v in note["outputs"].items():
                assert sha(dest/k)==v
        else:
            reader.inspect(title,z,opened)
    target=N/"public"/"combined"
    target.mkdir(parents=True,exist_ok=True)
    assert not (target/"manifest.json").exists()
    overall,subsets,stages,meta=cohort(design,opened)
    tab(target/"priority.tsv",overall)
    tab(target/"strata.tsv",subsets)
    tab(target/"ceilings.tsv",stages)
    js(target/"manifest.json",dict(locks={k:v[-1]for k,v in design.items()},policy=sha(N/"decisions/combined.json"),
        summary=meta,program=signed(*SPEC),outputs={p.name:sha(p)for p in target.glob("*.tsv")}))
    log("signed complete",sha(target/"manifest.json"))
    for row in overall:
        if row["registered_family_primary"] or row["selected_in_families"] or row["family"]in ("control","refit"):
            log("priority",row["method"],row["first"],row["records"],round(row["map10"],6),row["recovered_only"],row["lost_only"])

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--grade",action="store_true")
    with threadpool_limits(1):
        run(p.parse_args().grade)
