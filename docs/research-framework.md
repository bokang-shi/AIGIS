# Research framework

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

The optional `aigis.framework` namespace provides explicit evidence and model interfaces.
The chemical constructor, presets, retrieval, ranking and JSON output retain their previous behaviour.
These interfaces do not establish a new predictor or an independently validated improvement.

```mermaid
flowchart LR
    C[Chemical prediction] --> F[Aligned feature bundle]
    M[Static target metadata] --> F
    G[Supplied protein graph] --> R[Relational evidence]
    C --> R
    R --> F
    X[Additional evidence blocks] --> F
    P[Candidate proposals] --> F
    F --> T[Explicit training roles and groups]
    T --> A[Versioned research model]
    F --> I[Inference]
    A --> I
    I --> E[Known-positive retrieval evaluation]
```

## Install and run

```bash
python -m pip install '.[ml]'
python examples/research_demo.py --output demo_output
aigis research inspect demo_output/features
aigis research train --features demo_output/features --architecture D --output another_model
aigis research predict --features demo_output/features --model another_model --trusted-model --top-k 3 --output predictions.json
```

The demo generates synthetic scores, a graph, named feature columns, train/test roles,
four A/B/C/D models, reloads each saved model, and evaluates only its synthetic held queries.
No benchmark, reference download or pretrained research artifact is bundled.
Install `.[biology]`, `.[structure]` or `.[pharmacology]` only when a downstream adapter
needs SciPy, Biopython or pandas. `ml` supplies the conventional research learners.
The core package imports none of these optional libraries.

## Evidence contracts

`EvidenceVector` declares a target order, finite values and provenance.
`ProteinGraph.from_edges` loads explicitly mapped PPI, structural or other supplied edges.
`annotation_graph` computes Jaccard from supplied sets such as domains or functions;
`aligned_sequence_graph` compares shared known positions in already aligned sequences.
These convenience constructors do not acquire, align or certify biological data.
Dense graphs suit small and moderate protein universes; use external sparse construction
for very large graphs and explicitly reduce to the desired target universe.
An isolated node contributes zero propagated evidence. Unknown IDs and order mismatches fail.
Keep availability indicators separate from a zero score when absence has a different meaning.

`FeatureBundle` aligns query-target rows, blocks, column names, target order, scaffold/group
identities and roles. `TargetTable.from_mapping` explicitly maps supplied rows to the
declared target order. Use `None` for missing evidence and retain the separate availability
mask. Unknown or omitted IDs fail. `table.gather(target_columns)` supplies aligned M rows.
Represent structural, pocket, pharmacological or compatibility features as extra named blocks.
Select each extra explicitly. Providers must record source release, mapping policy,
availability, preprocessing fit population and construction parameters in provenance.
Column names default to positional strings; supply meaningful names to detect reordered inputs.
The contract cannot verify biological mapping correctness or detect an array whose values
were permuted but whose declared names were left unchanged.

| Architecture | Required blocks |
|---|---|
| A | C |
| B | C, M |
| C | C, R |
| D | C, M, R |

These letters denote block roles. They do not encode any particular historical feature recipe,
hyperparameter selection procedure or pretrained model.
Use `bundle.matrix('D', extra=('pocket',))` to add an explicit extension.
Missing blocks fail instead of substituting a different method.

## Training and inference

`train_ranker` supports logistic regression with scaling and histogram gradient boosting.
Only the explicitly selected train/development/reference roles enter fitting. A group shared
between fitting and held roles raises an error. Fit preprocessing upstream on the permitted
training population; the package cannot undo leakage in user-supplied features.
Binary zero labels mean unrecorded relevance unless their source explicitly establishes inactivity.
Neither learner produces a calibrated binding probability by default.

Models store target-order and feature-column contracts, training groups and sklearn version.
Training is separate from `ResearchRanker.load(..., trusted=True).predict(...)`.
Joblib models are executable Python objects. Load only trusted local artifacts.
Checksums detect changes relative to a manifest; they do not authenticate an untrusted source.
Version mismatches fail explicitly. Model selection, cross-fitting and independent evaluation
remain the caller's responsibility; this API performs no implicit search.

`expand_candidates` retains the original pool, deduplicates proposed additions and can match
the actual number of additions per query across routes. Zero-evidence queries remain present.
Ligand retrieval k, graph neighbourhood size and final target budget K are separate settings.
Candidate selection precedes feature construction; ranking cannot recover omitted candidates.

`evaluate` requires the same query population and nonempty known positives. AP@K divides by
all known positives, precision uses fixed K, and recall retains the full truth denominator.
MRR and candidate recall use the full supplied ordering. Supply full pools to measure full-pool
coverage; a top-K prediction file alone cannot establish coverage outside K.

## Artifact format and maturity

Every artifact directory contains schema-versioned `manifest.json` and checksummed files.
The manifest declares kind, maturity, provenance, ordered target IDs and their hash.
NPZ arrays disallow pickle/object types. Path escapes, changed bytes, duplicate target IDs,
misaligned rows, nonfinite inputs and conflicting feature contracts fail explicitly.
Model loading additionally requires a trusted flag.

| Component | Status | Meaning |
|---|---|---|
| Existing chemical interfaces | Stable | Previous defaults and APIs retained |
| Artifact, feature, graph and candidate interfaces | Research | Tested infrastructure; no biological improvement implied |
| Generic logistic/HGB integration | Research | Explicit fit/inference workflow, no automatic selection |
| Supplied structure/pocket/pharmacology blocks | Experimental | Their usefulness requires separate evaluation |
| Legacy unpublished model recipes and weights | Not distributed | Local research artifacts and disclosure review required |

No scientific dataset, benchmark labels, pretrained research model or unpublished experimental
implementation is included in the public package. See [LICENSING.md](../LICENSING.md) for
the unresolved rights position. This version adds no licence grant or redistribution permission.
