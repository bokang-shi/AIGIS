"""Fresh AIGIS predictions against frozen Phase II-C outputs; no parameter selection."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from rdkit import rdBase
from aigis import ChemicalPredictor, ReferenceData, load_configuration
from aigis.chemistry.fingerprints import parse_smiles
from aigis.data.reference import sha256

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def records(path):
    path = Path(path)
    with (gzip.open(path, "rt", encoding="utf-8", newline="") if path.suffix == ".gz" else path.open(encoding="utf-8-sig", newline="")) as handle:
        yield from csv.DictReader(handle, delimiter="\t")

def metrics(order, truth, K):
    if not truth:
        raise ValueError("Empty known annotations have undefined recall/AP")
    hits = [int(x in truth) for x in order]
    n = len(truth)
    accumulated = 0
    ap = 0.
    for rank, hit in enumerate(hits[:K], 1):
        accumulated += hit
        if hit:
            ap += accumulated / rank
    return {"precision_at_k": sum(hits[:K]) / K, "recall_at_k": sum(hits[:K]) / n,
            "ap_at_k": ap / n, "candidate_retrieval_recall": sum(hits) / n,
            "candidate_count": len(order)}

def validate(reference, workspace, phase2c_data, phase2_data, biology_data, output, summary_output=None, phase2b_data=None):
    started = time.perf_counter()
    workspace, phase2c_data, phase2_data, biology_data, output = map(Path, (workspace, phase2c_data, phase2_data, biology_data, output))
    output.mkdir(parents=True, exist_ok=True)
    annotation = load(phase2_data / "inputs/annotations.json")
    query_ids = load(phase2c_data / "inputs/complete.json")["query_ids"]
    eligible = set(annotation["eligible_queries"])
    split = {r["query_id"]: r["split"] for r in records(workspace / "biological_augmentation/phase2/reports/query_split.tsv")}
    catalog = load(workspace / "chemical_refinement/phase2c_2026-12-04/reports/case_catalog.json")["cases"]
    prior_metrics = {(r["case_id"], r["query_id"], int(r["target_budget"])): r
        for r in records(phase2c_data / "results/per_drug_metrics.tsv.gz") if r["annotation_set"] == "P"}
    qchecks, metric_rows = [], []
    summaries = {}
    with ReferenceData(reference) as ref:
        index = ref.protein_index
        np.testing.assert_array_equal(index.global_indices, np.load(phase2c_data / "predictions/protein_indices.npy"))
        global_rows = sorted(records(biology_data / "processed/protein_index.tsv.gz"), key=lambda r: int(r["protein_index"]))
        digest = hashlib.sha256(json.dumps([[int(r["protein_index"]), r["uniprot_accession"]] for r in global_rows], separators=(",", ":")).encode()).hexdigest()
        if digest != index.global_order_sha256:
            raise AssertionError("Global protein index differs from the biological reference")
        from scipy import sparse
        network_checks = []
        ppi_index = list(records(phase2_data / "matrices/protein_index.tsv"))
        if [(int(r["protein_index"]), r["uniprot_accession"]) for r in ppi_index] != [(int(r["protein_index"]), r["uniprot_accession"]) for r in global_rows]:
            raise AssertionError("PPI matrix metadata use another protein index")
        for path in sorted((phase2_data / "matrices").glob("*.npz")):
            matrix = sparse.load_npz(path)
            index.assert_network_index(global_order_sha256=digest, shape=matrix.shape)
            if not set(matrix.nonzero()[0]).issubset(set(index.global_indices)):
                raise AssertionError("Target-restricted PPI contains out-of-universe nodes")
            network_checks.append({"matrix": path.name, "shape": list(matrix.shape)})
        # Remap archived runtime paths through the supplied root rather than using machine-specific paths.
        p2b_manifest = load(workspace / "biological_augmentation/phase2b/reports/artifact_manifest.json")
        sequence_root = Path(phase2b_data) if phase2b_data else phase2_data.parent.parent / "phase2b" / phase2_data.name
        sequence_entries = [r for r in p2b_manifest["files"] if r["path"].replace("\\", "/").endswith("/matrices/permissive_identity.npz")]
        for entry in sequence_entries:
            path = sequence_root / "matrices/permissive_identity.npz"
            if not path.exists():
                raise FileNotFoundError("Archived sequence matrix unavailable; remap the research runtime before validation")
            if sha256(path) != entry["sha256"]:
                raise AssertionError("Sequence matrix checksum differs from its archived provenance")
            matrix = sparse.load_npz(path)
            index.assert_network_index(global_order_sha256=digest, shape=matrix.shape)
            compact = matrix[index.global_indices][:, index.global_indices]
            index.assert_network_index(global_order_sha256=digest, shape=compact.shape, target_indices=index.global_indices)
            network_checks.append({"matrix": path.name, "shape": list(matrix.shape), "compact_shape": list(compact.shape)})
        for name in ["moltar_pred_2025", "maccs_anchor", "aigis_default"]:
            cfg = load_configuration(name)
            rep = "maccs" if cfg.fingerprint == "maccs" else "morgan_r3"
            rule = "fixed" + str(cfg.ligand_k)
            case = next(r for r in catalog if r["representation"] == rep and r["similarity"] == "dice" and
                        r["retrieval"] == rule and r["scorer"] == cfg.scoring and not r.get("adjustment") and not r.get("activity_mode"))
            with np.load(phase2c_data / "predictions" / (case["case_id"] + ".npz")) as old:
                old_scores, old_orders, old_ranks = old["scores"], old["orders"], old["best_rank"]
            features = np.load(phase2c_data / "retrieval" / (rep + "_" + rule + "_features.npz"))
            neighbours = {}
            for row in records(phase2c_data / "retrieval" / (rep + "_" + rule + "_ligands.tsv.gz")):
                neighbours.setdefault(row["query_id"], []).append(row)
            predictor = ChemicalPredictor(ref, cfg)
            for qi, q in enumerate(query_ids):
                smiles = annotation["queries"][q]["smiles"]
                result = predictor.analyze(smiles)  # SMILES-only API, not cached benchmark-query predictions.
                if result.excluded_reference_positions:
                    raise AssertionError("The frozen benchmark reference has unexpected additional exclusions: " + q)
                if ref.exclusions(smiles, parse_smiles(smiles), q) != result.excluded_reference_positions:
                    raise AssertionError("Known-ID and SMILES-only exclusions differ: " + q)
                expected = neighbours[q]
                if [r.ligand_id for r in result.retrieved_ligands] != [r["ligand_id"] for r in expected]:
                    raise AssertionError("Retrieved ligand identities/order differ")
                np.testing.assert_array_equal([r.reference_position for r in result.retrieved_ligands], [int(r["reference_position"]) for r in expected])
                np.testing.assert_array_equal([r.similarity for r in result.retrieved_ligands], [float(r["dice"]) for r in expected])
                # Phase II-C's ID-order score file is a union indicator. Its actual chemical evidence is maximum.
                vector_expected = features["maximum"][qi] if cfg.scoring == "id_order" else old_scores[qi]
                np.testing.assert_array_equal(result.vector, vector_expected)
                np.testing.assert_array_equal(result.best_supporting_ranks, old_ranks[qi])
                order = np.array([r.global_protein_index for r in result.predictions], dtype=int)
                np.testing.assert_array_equal(order, old_orders[qi][old_orders[qi] >= 0])
                expected_support = {}
                for row in expected:
                    for t in row["target_chembl_ids"].split(";"):
                        if t in annotation["target_mapping"]:
                            expected_support.setdefault(t, []).append((row["ligand_id"], float(row["dice"])))
                for protein in result.predictions:
                    pairs = list(zip(protein.supporting_ligand_ids, protein.supporting_similarities))
                    if pairs != expected_support[protein.chembl_target_id]:
                        raise AssertionError("Target support sets or their order/scores differ")
                global_vector = index.to_global(result.vector)
                np.testing.assert_array_equal(global_vector[index.global_indices], result.vector)
                if np.count_nonzero(global_vector) != np.count_nonzero(result.vector):
                    raise AssertionError("Unsupported global proteins receive nonzero evidence")
                qchecks.append({"configuration": name, "query_id": q, "ligands": len(expected),
                    "candidate_proteins": len(result.predictions), "ligand_order_exact": True,
                    "similarities_exact": True, "support_exact": True, "vector_exact": True, "ranking_exact": True})
                if q in eligible:
                    truth = {int(annotation["target_mapping"][t]["protein_index"]) for t in annotation["truth"]["P"][q]}
                    for K in [5, 10, 20, 50]:
                        measured = metrics(order, truth, K)
                        prior = prior_metrics[case["case_id"], q, K]
                        for key, value in measured.items():
                            if not np.isclose(value, float(prior[key]), rtol=0, atol=1e-12):
                                raise AssertionError("Metric differs from frozen Phase II-C: " + key)
                        metric_rows.append({"configuration": name, "query_id": q, "split": split[q], "target_budget": K, **measured})
                if (qi + 1) % 20 == 0:
                    print(f"{name}: {qi + 1}/100 fresh-query equivalence checks", flush=True)
            summaries[name] = {}
            for label in ["development", "held_out"]:
                summaries[name][label] = {}
                for K in [5, 10, 20, 50]:
                    rows = [r for r in metric_rows if r["configuration"] == name and r["split"] == label and r["target_budget"] == K]
                    summaries[name][label][str(K)] = {"drugs": len(rows), **{
                        key: float(np.mean([r[key] for r in rows])) for key in metrics([], {0}, K)}}
            predictor.close()
        protein_meta = {"compact_count": len(index.records), "global_count": index.global_size,
                        "compact_sha256": index.sha256, "global_order_sha256": digest, "matrix_checks": network_checks}
        reference_count = ref.manifest["reference_count"]
    for filename, rows in [("per_query_equivalence.tsv", qchecks), ("per_drug_metrics.tsv", metric_rows)]:
        with (output / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    summary = {"status": "passed", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": {"rdkit": rdBase.rdkitVersion, "numpy": np.__version__}, "reference_ligands": reference_count,
        "query_configuration_checks": len(qchecks), "metric_rows_checked": len(metric_rows),
        "complete_vectors_and_rankings_exact": True, "individual_ligands_scores_support_exact": True,
        "metrics_absolute_tolerance": 1e-12, "index": protein_meta, "results": summaries,
        "discrepancies": ["The legacy ID-order NPZ stores a supported-union indicator; AIGIS C exposes actual maximum Dice, checked against the original maximum feature vector. Legacy ranking remains exact."],
        "interpretation": "Software equivalence on a previously examined restricted exploratory benchmark; no parameter selection or independent biological validation.",
        "wall_seconds": time.perf_counter() - started}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if summary_output:
        path = Path(summary_output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ["reference", "workspace", "phase2c-data", "phase2-data", "biology-data", "output"]:
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--summary-output", help="Optional sanitized aggregate JSON; never includes SMILES, query IDs or absolute paths")
    parser.add_argument("--phase2b-data", help="Optional explicit root for archived sequence matrices")
    args = parser.parse_args()
    validate(args.reference, args.workspace, args.phase2c_data, args.phase2_data, args.biology_data, args.output, args.summary_output, args.phase2b_data)

if __name__ == "__main__":
    main()
