# AIGIS · Phase XX private research interface

Start with the [Phase XX results and recommendations](CLOSEOUT.md).

Use this directory to prepare a chemical library, run an installed research model and audit its output. The single request format covers both target axes. The [Phase XIX record](../phase19/README.md) and [Phase XVIII archive](../phase18/README.md) describe their original experiments. Production follows a separate release process.

A [standalone CPU launcher](DIRECT.md) scores the established catalogue directly from molecular input. It includes an identity check, explicit withholding and optional response evidence. It has a separate experimental output schema.

The [calibrated molecular worker](CANDIDATE.md) adds the new Tanimoto model, checks development chemistry and combines ranked evidence across a supplied library. It is an opt-in private research build.

## What the model returns

Each query receives ten distinct human protein accessions in rank order. The optional measured-response field attaches supporting information after ranking. It never changes membership or order. A missing endpoint margin says why it is absent. In particular, no observed response for a nominated protein is implied by a rank.

The [frozen six-stage architecture](../../docs/architecture.md) is unchanged. The code below selects a research installation, validates the evidence at the two process boundaries and formats the results. It does not replace the public package.

| Stage | Responsibility | Private implementation |
|---|---|---|
| 1 | Molecular input and representation | Validate a single standardised parent per row. Preserve charge, isotopes and stereochemistry. Canonicalise before seeded molecular processing. |
| 2 | Molecular prediction and reference-ligand evidence | Use installed encoders, real molecular features and signed historical banks. |
| 3 | Protein-aware candidate generation | Keep the eligibility mask bound to the selected target axis. The newer reviewed axis has its own nomination and admission rules. |
| 4 | Integration, admission and ranking | Independent Prediction processes one query at a time conceptually. Joint Prediction allows eligible related molecules from the submitted library to share evidence. |
| 5 | Pharmacological refinement and selectivity | Preserve each installed retrieval policy. The separately requested response model may describe nominated pairs but cannot replace the ranking. |
| 6 | Ranked protein-target output | Verify ten unique accessions, row order, model origin and response availability. Emit JSON and TSV with a completion receipt. |

For a repeatability check on the established catalogue, see [isolated computation](ESTABLISHED.md#isolating-three-batch-sensitive-calculations) and the [optional library sensitivity check](ESTABLISHED.md#optional-library-sensitivity). Both are explicit operator choices. The sensitivity check leaves the ranking unchanged.

## Supported operating points

| Coverage | Strategy | Objective | Internal selection |
|---|---|---|---|
| established | Independent Prediction | balanced | `registered_dominance_admitted` |
| established | Independent Prediction | recovery | `registered_dominance` |
| established | Joint Prediction | balanced | `previous_prefix` |
| reviewed | Independent Prediction | balanced | `full, admit_moderate` |
| reviewed | Independent Prediction | selective | `early, admit_moderate` |
| reviewed | Independent Prediction | recovery | `early, conditional` |
| reviewed | Joint Prediction | balanced | `tail`, protects the first five of the recovery order |
| reviewed | Joint Prediction | recovery | `consensus` |

The established axis has 2,117 eligible targets within the 2,637-index historical layout. The reviewed axis has 20,429 entries, through the 2024 installation. It includes proteins with limited direct evidence. Preserve indicators of historical support, nomination and peer contribution where available. A wider catalogue alone offers no assurance of useful retrieval on completely unsupported proteins.

These operating points are development options. Selective does not assert calibrated confidence. Joint effects depend on the composition of the library. Rows without sufficient peer evidence can fall back to Independent Prediction. Rows with an identity alert retain the installed guard and suppress the response margin. Report the actual applied policy for every molecule.

A trusted operator can compare batch and strict molecular inference, a faster CPU implementation, restored proposal populations and a reconstruction of the historical acquisition calculation. Optional rankings cover receptor agreement, measurement reporting and adaptive Joint Prediction. See [established catalogue details](ESTABLISHED.md) for the request constraints, evidence and operator commands. The application request and default policies stay the same.

## Prepare a request

Use Python 3.11 from the repository root. No private assets are required for contract tests or input preparation. Chemical validation needs RDKit. A separate, trusted RDKit Python can be passed with `--chemistry-python`.

```bash
python -B -m unittest research.phase20.test_interface
python -B -m research.phase20 prepare research/phase20/example.json work_prepared
```

The example contains two small molecules. It is an input demonstration with no claimed biological activities. The output directory must be new. `prepared.json` binds the request and the two normalised representations. Hashes of normalised inputs may agree for equivalent SMILES. The request also preserves a digest of the submitted fields in deterministic JSON order.

## Predict with authorised assets

The repository intentionally omits fitted weights, historical chemical banks, full private receipts and proprietary reference data. A worker needs the appropriate provisioned installation. No command contacts a prediction website or submits jobs. Run resource-intensive commands in the allocated environment. Use a fresh process for each job, Python assertions enabled, LF source files and a private output location.

**Reviewed catalogue** runs directly from the request on a scheduled CPU worker. The installation must expose the pinned reviewed model and its compatible interpreter and packages. `XVIII` is the private release root, `THREADS` is the allocation, `TMPDIR` is private scratch and `AIGIS_REVIEW_PYTHON` is the trusted chemistry interpreter. `PYTHONPATH` must include the research checkout and required package sources. The reviewed launcher checks the model release inventory before execution. A private worker stores the original internal result separately.

```bash
python -B -m research.phase20 predict research/phase20/example.json review_result \
  --chemistry-python "$AIGIS_REVIEW_PYTHON" --threads 4
```

**Established catalogue** uses a fresh upstream molecular call for the same canonical SMILES, followed by CPU ranking. Change the example's coverage to `established`. The archival encoder accepts 1–160 rows per call. The [kernel installation](CANDIDATE.md#larger-collections) accepts up to 512 in one request. Keep an entire Joint library together. Ambiguous mixtures, mapped atoms and wildcard structures are rejected. Explicitly standardise a parent beforehand if needed.

```bash
python -B -m research.phase20 encode established.json packet \
  --molecular-config "$MOLECULAR_CONFIG" --chemistry-python "$CHEMISTRY_PYTHON"
python -B -m research.phase20 predict established.json established_result \
  --bridge packet --receipt-sha256 "$EXPECTED_MOLECULAR_RECEIPT" \
  --chemistry-python "$AIGIS_REVIEW_PYTHON" --threads 6
```

The first command runs the CUDA encoder. Its standard output ends with the trusted receipt digest. Pass that digest separately to the scheduled CPU worker with the fresh directory and original request. Retain the exact bytes of `receipt.json`, `frozen/request.json` and `frozen/input.npz`. The CPU worker rejects a withheld-role packet, an unmatched canonical input or changed bytes. Do not derive the expected digest from untrusted upload contents.

The private encoder JSON specifies `assets`, `source`, `native`, `graph_cache`, `nomination_python`, optional `python_extra`, and `threads`. Choose `verification` equal to `full` for an initial check, or supply an authenticated `resource_stamp` for the existing installation. Use the provisioned NumPy 2.4.6 engines, CUDA with the recorded high precision policy for the encoder, and a separate CPU environment for ranking. The CPU installation requires the signed historical release roots `XIX`, `WORK` and `LAST`, the submission release identifier `REL` and normal scheduled-worker variables. No user-supplied Python path is accepted in the request.

**Separate response evidence** requires `response` set to true and `--response-config` pointing to private JSON with three absolute paths. `original_weights` locates the moleculeV model folders, `graded_weights` locates ladder and concert, and `axis` is the exact 2,607-accession file. The [response manifest](response/weights.json) binds three seeds, four snapshots per seed and three models. The worker verifies lengths, digests, training identity and basis before loading weights. The score combines equally weighted endpoint tails, standardises the active versus weak log-odds within the query, then averages the three models at 0.50, 0.25 and 0.25. Larger values favour the recorded active class. Compare them within a molecule. The score has no physical concentration units or probability interpretation and no cross-query calibration guarantee.

## How to interpret the evidence

The established adapter pins the selected molecular algorithm and its compatible CPU worker. Historical benchmark forecasts also depend on held training roles, earlier vs later banks and shared development choices. Even small changes in batch shape or arithmetic can move a tree split. Track fresh end-to-end results separately from archived scores. The optional agreement policy uses a mean over four roles for fresh inference. Original development comparisons use the applicable excluded roles. See also the [separate double-cold development studies](crossed/README.md).

Read [the private staging plan and API contract](STAGING.md) before wiring the UI. Keep the public synthetic example unchanged. A successful private call does not qualify a model for public service.

The [shared-report Joint Prediction experiment](joint/README.md) is a separate CPU worker for cleared libraries on the Original axis. It has its own historical models and its own paired controls. The supported staging modes above remain unchanged.

## Where to find the evidence

- [Native reproduction](native/TECHNICAL_F.md), [molecular calibration](native/KERNEL_RESULTS.md) and [CPU loading and latency](native/KERNEL_WORKER.md).
- [Fixed benchmark admission](admission/ADMISSION_NUMBERS.md) and [neural ranking](ranking/README.md). These results remain separate from the raw-input worker.
- [Whole-library comparisons](joint/TANIMOTO_EVIDENCE.md), [protein contribution and measured weak returns](biology/README.md) and [double exclusion](crossed/README.md).
- [Method-specific competition](competition/RECORD.md) and [measured-pair response](response/TRANSFER.md).
- [Proposed manuscript and reproducible panels](manuscript/README.md). All estimates are development results.

## Offline verification

With Python 3.11, NumPy, SciPy, pandas, scikit-learn, threadpoolctl and RDKit installed, run `python -B research/phase20/check_research.py` from the repository root. Use LF files and keep assertions enabled. This runs interface and synthetic tests, checks the signed aggregate tables, rebuilds the proposed panels in an isolated temporary directory and verifies the native manifests without loading molecular records or model weights. Inspect skips when optional dependencies are missing.

For an installed private pilot, choose among the [molecular and library configurations](CANDIDATE.md) on the established catalogue. The [full reviewed workflow](README.md#supported-operating-points) uses a separate model. The last experimental admission rules and the measured-response alternatives remain separate research studies.
