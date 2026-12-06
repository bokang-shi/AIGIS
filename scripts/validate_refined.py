"""Fresh-query equivalence to the frozen Phase III selection; no parameter search."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from aigis import ChemicalPredictor, ReferenceData, load_configuration
from aigis.chemistry.scoring import aggregate_evidence
from validate_equivalence import metrics, records

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def validate(reference, phase3_data, phase2_data, phase2c_data, output, summary_output=None):
    started = time.perf_counter()
    phase3_data, phase2_data, phase2c_data, output = map(Path, (phase3_data, phase2_data, phase2c_data, output))
    output.mkdir(parents=True, exist_ok=True)
    annotation = load(phase2_data / "inputs/annotations.json")
    query_ids = load(phase2c_data / "predictions/query_ids.json")
    axes = load(phase3_data / "metrics/axes.json")
    if axes["query_ids"] != query_ids:
        raise AssertionError("Frozen query ordering differs")
    frozen_metrics = np.load(phase3_data / "metrics/all_cases_PDA.npy", mmap_mode="r")
    case_id = "chem_morgan_r2_k50_count"
    case = load(phase3_data / "cases.json")[case_id]
    if not (case["representation"] == "morgan_r2" and case["retrieval"] == "k50" and case["aggregation"] == "count" and set(case["depths"]) == {50}):
        raise AssertionError("Frozen selected configuration differs from the requested parameters")
    cfg = load_configuration("moltarpred_refined")
    if cfg.fingerprint_spec != {"fingerprint":"morgan", "radius":2, "bits":2048, "bond_types":True, "chirality":False} or cfg.similarity != "dice" or cfg.ligand_k != 50 or cfg.scoring != "count" or cfg.score_normalization != "none" or cfg.association_weighting != "binary":
        raise AssertionError("Implemented refined preset differs from the frozen methodology/request")
    frozen = np.load(phase3_data / ("predictions/" + case_id + ".npz"))
    neighbours = np.load(phase3_data / "similarities/morgan_r2_top2000.npz")
    pairs = np.load(phase3_data / "inputs/associations.npz")
    A = sparse.csr_matrix((np.ones(len(pairs["ligand"])), (pairs["ligand"], pairs["target"])), shape=(867955,2637))
    ligand_ids = load(phase3_data / "inputs/ligand_ids.json")
    split = {r["query_id"]:r["split"] for r in records(phase3_data / "inputs/query_groups.tsv")}
    checks, measured_rows, custom = [], [], []
    with ReferenceData(reference) as ref:
        if ref.protein_index.sha256 != "0ef62f7c4a6f14c67be5426864fb6859fd3fb6e9403cd2ec85c610f4edf6b1d7":
            raise AssertionError("Protein index differs")
        np.testing.assert_array_equal(ref.protein_index.global_indices, np.load(phase2c_data / "predictions/protein_indices.npy"))
        predictor = ChemicalPredictor(ref, cfg)
        for qi,q in enumerate(query_ids):
            result = predictor.analyze(annotation["queries"][q]["smiles"])
            if result.excluded_reference_positions:
                raise AssertionError("Unexpected additional exclusion in the frozen benchmark")
            expected_positions = neighbours["positions"][qi,:50]
            expected_similarities = neighbours["dice"][qi,:50]
            np.testing.assert_array_equal([r.reference_position for r in result.retrieved_ligands], expected_positions)
            np.testing.assert_array_equal([r.ligand_id for r in result.retrieved_ligands], [ligand_ids[p] for p in expected_positions])
            np.testing.assert_array_equal([r.similarity for r in result.retrieved_ligands], expected_similarities)
            sub = A[expected_positions].tocoo()
            positive = expected_similarities[sub.row] > 0
            rr,cc = sub.row[positive],sub.col[positive]
            vv = expected_similarities[rr]
            counts = np.bincount(cc, minlength=2637)
            sums = np.bincount(cc, weights=vv, minlength=2637)
            maxima = np.zeros(2637);np.maximum.at(maxima,cc,vv)
            means = np.divide(sums, counts, out=np.zeros(2637), where=counts>0)
            np.testing.assert_array_equal(result.vector, counts)
            np.testing.assert_array_equal(result.vector / len(expected_positions), frozen["scores"][qi])
            for actual,expected in [(result.supporting_ligand_counts,counts),(result.maximum_similarities,maxima),(result.mean_similarities,means),(result.sum_similarities,sums)]:
                np.testing.assert_array_equal(actual,expected)
            order = np.array([p.vector_index for p in result.predictions],dtype=int)
            np.testing.assert_array_equal(order,frozen["orders"][qi][frozen["orders"][qi]>=0])
            for row in result.predictions:
                c = row.vector_index;mask = cc==c;support_ranks = rr[mask]
                np.testing.assert_array_equal(row.supporting_ligand_ids,[ligand_ids[expected_positions[r]] for r in support_ranks])
                np.testing.assert_array_equal(row.supporting_similarities,expected_similarities[support_ranks])
                if row.chemical_evidence_score != counts[c] or row.supporting_ligand_count != counts[c] or result.best_supporting_ranks[c] != int(support_ranks.min()+1):
                    raise AssertionError("Score/support/tie evidence differs")
            if q in annotation["eligible_queries"]:
                truth={int(annotation["target_mapping"][t]["protein_index"]) for t in annotation["truth"]["P"][q]}
                global_order=np.array([p.global_protein_index for p in result.predictions])
                for ki,K in enumerate([5,10,20,50]):
                    m=metrics(global_order,truth,K)
                    actual=np.array([m[k] for k in ["ap_at_k","precision_at_k","recall_at_k","candidate_retrieval_recall","candidate_count"]]+[int(len(order)>0)])
                    np.testing.assert_allclose(actual,frozen_metrics[axes["case_ids"].index(case_id),0,qi,ki],atol=1e-14,rtol=0)
                    measured_rows.append({"query_id":q,"split":split[q],"K":K,**m})
            checks.append({"query_id":q,"ligands":len(expected_positions),"candidates":len(order),"retrieval_similarities_support_features_raw_counts_normalized_vector_and_order_exact":True})
            if (qi+1)%20==0:print("refined:",qi+1,"/100 fresh predictions",flush=True)
        # Predefined software checks, not new method selection. Reuse immutable reference fingerprints.
        for name,old in [("moltarpred_2025","moltar_pred_2025"),("moltarpred_max","aigis_default")]:
            a,b=load_configuration(name),load_configuration(old)
            da,db=a.to_dict(),b.to_dict();da.pop("name");db.pop("name")
            if da!=db:raise AssertionError("Alias method differs")
            left,right=ChemicalPredictor(ref,a),ChemicalPredictor(ref,b)
            for q in query_ids[:3]:
                smiles=annotation["queries"][q]["smiles"];x,y=left.analyze(smiles),right.analyze(smiles)
                np.testing.assert_array_equal(x.vector,y.vector)
                if x.predictions!=y.predictions or x.retrieved_ligands!=y.retrieved_ligands:raise AssertionError("Alias predictions differ")
                custom.append({"configuration":name,"fresh_query_alias_check":True})
        for metric in ["dice","tanimoto"]:
            for scorer in ["maximum","count","sum","mean"]:
                c=replace(cfg,name="custom_software_check",similarity=metric,scoring=scorer)
                p=ChemicalPredictor(ref,c)
                q=query_ids[0];x=p.analyze(annotation["queries"][q]["smiles"])
                values=neighbours["dice"][0,:50]
                if metric=="tanimoto":values=values/(2-values)
                positions=neighbours["positions"][0,:50]
                # Independent sparse target reduction from frozen retrieval, not the API scorer.
                sub=A[positions].tocoo();good=values[sub.row]>0;columns=sub.col[good];v=values[sub.row[good]]
                n=np.bincount(columns,minlength=2637);s=np.bincount(columns,weights=v,minlength=2637);mx=np.zeros(2637);np.maximum.at(mx,columns,v)
                expected={"maximum":mx,"count":n,"sum":s,"mean":np.divide(s,n,out=np.zeros(2637),where=n>0)}[scorer]
                np.testing.assert_array_equal(x.vector,expected);custom.append({"similarity":metric,"scoring":scorer,"fresh_vector_exact":True})
        for scorer in ["count","sum"]:
            p=ChemicalPredictor(ref,replace(cfg,scoring=scorer,score_normalization="divide_by_retrieved"))
            q=query_ids[0];x=p.analyze(annotation["queries"][q]["smiles"])
            raw=ChemicalPredictor(ref,replace(cfg,scoring=scorer)).analyze(annotation["queries"][q]["smiles"])
            np.testing.assert_array_equal(x.vector,raw.vector/len(x.retrieved_ligands));custom.append({"scoring":scorer,"explicit_normalization_exact":True})
    results={}
    for cohort in ["development","held_out"]:
        results[cohort]={}
        for K in [5,10,20,50]:
            rows=[r for r in measured_rows if r["split"]==cohort and r["K"]==K]
            results[cohort][str(K)]={"drugs":len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in metrics([],{0},K)}}
    summary={"status":"passed","checked_utc":datetime.now(timezone.utc).isoformat(),"preset":"moltarpred_refined","fresh_query_configuration_checks":len(checks),"primary_metric_rows_checked":len(measured_rows),"additional_fresh_alias_and_custom_checks":len(custom),"raw_counts_exact":True,"raw_counts_divided_by_k_match_frozen_vector_exactly":True,"retrieval_similarities_support_features_rankings_exact":True,"protein_count":2637,"reference_ligands":867955,"results":results,"discrepancies":["Phase III stored n/k; this API explicitly returns raw n. Normalized vectors, complete rankings and metrics match.","Unsupported API support ranks retain the reference-count+1 sentinel; Phase III cached full-reference ranks also outside retrieval. Only supported ranks enter predictions; those match exactly."],"interpretation":"Software equivalence, not another optimization or independent scientific validation","wall_seconds":time.perf_counter()-started}
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    (output/"per_query_checks.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")
    (output/"per_drug_metrics.json").write_text(json.dumps(measured_rows,indent=2)+"\n",encoding="utf-8")
    if summary_output:Path(summary_output).write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print("Refined validation passed",len(checks),"queries",len(measured_rows),"metric rows",flush=True)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ["reference","phase3-data","phase2-data","phase2c-data","output"]:p.add_argument("--"+flag,required=True)
    p.add_argument("--summary-output");a=p.parse_args()
    validate(a.reference,a.phase3_data,a.phase2_data,a.phase2c_data,a.output,a.summary_output)
