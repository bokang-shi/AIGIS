# AIGIS Phase XVIII | Research branch

This branch preserves the 26 December development record. The [six-stage architecture](../../docs/architecture.md), production predictor and recovery commit `635623746256a9ca88e7ac137099340606c92008` are unchanged. No independent evaluation has been opened. The released package does not import this research tree.

Start with [the results and limitations](RESULTS.md) and [continuation priorities](CONTINUE.md). Only source, settings, aggregate results and digests belong in this repository. The approved operator copy of the handover contains the storage map, exact jobs and restricted resources.

## Which result can I use?

| Scope | Evidence | Status |
|---|---|---|
| Original 2,117 eligible outputs | Independent Prediction .75829144 maximum or .75800309 balanced | Reproducible grouped development rankings. The two blocks use different fitted assets. No production promotion. |
| 20,429 reviewed human accessions through 2023 | Protected and union Independent Prediction, library-based Joint Prediction with frozen background | Validated raw-input research packages. |
| Same catalogue refreshed through 2024 | Independent recovery, balanced or selective. Joint consensus or protected tail | Validated on 24 raw inputs and a separate four-input submission. Use the corrected graph. |
| Additional supported-slot policies | Spaced peers and three fingerprint partitions | Saved-feature replay passed. Raw service integration is pending. |
| Wider, relational and orthology routes | Larger proposal sets, biological relationships and cross-species evidence | Experimental. Keep separate from the validated runners. |

## Verification from a clean checkout

From the repository root with Python 3.11 or newer, run the first command without private data. It checks SHA-256 for the source selection, three sealed release dependency sets and the four PBS launcher templates. It compiles the Python files without running them. The optional second command requires NumPy, the authorized original grouped development bank and both forecast trees. It reconstructs the five pooled orders and checks six metrics for each. It never fits a model, scores a new molecule or discovers a holdout path.

```bash
python research/phase18/verify.py
python research/phase18/verify.py --benchmark "$BENCHMARK" --workstation "$WORKSTATION"
```

Use a workstation or an allocated compute node for private replay. The roots must contain `bank_dev.npz`, `fixed/prefix/admission_selected.npz` and `envelope/orders.npz` as identified in [artifacts.json](config/artifacts.json). The first file is relative to the benchmark root, the other two to the workstation root. The original target order and eligible mask remain separate from the reviewed protein index.

## Raw prediction on the staged PBS installation

The launchers expect the private environment setup, frozen checkout, fitted parent bundles and immutable release directories. [Runtime pins](config/runtime.json) specify the versions and launcher hashes. The public templates use the current account name for the scratch location. The original tested launchers stay in the operator archive. Installing this checkout alone cannot reconstruct the models.

Use a private UTF-8 file with exactly two tab-separated columns `query_id` and `smiles`. IDs must be distinct. Supply one standardized single-parent molecule per row. Keep related inputs together for Joint Prediction. Set `INPUT` to an absolute path without commas. Use only suitable development molecules after the chosen assay cutoff.

```bash
set -eu
umask 077
SRC="$(pwd)/research/phase18/ops"
RUN="$HOME/aigis/phase18-20261225"
: "${INPUT:?Set an absolute path to a private TSV}"
OUTPUT="$RUN/private-results/prediction-$(date -u +%Y%m%dT%H%M%S).json"
cd "$RUN/logs"
qsub -v "INPUT=$INPUT,OUTPUT=$OUTPUT,STRATEGY=recovery" "$SRC/use_community18.pbs"
```

For other through-2024 choices set `STRATEGY` to `balanced`, `selective`, `consensus` or `tail`. The last two are Joint Prediction. The job checks its pinned dependencies. After exit status zero, check the SUCCESS marker and compare the logged digest with `sha256sum "$OUTPUT"`. Inspect `applied`, the eligibility indicators and ten distinct accessions per query. A collision may invoke an earlier order. Scores express ranking priorities.

| Earlier option | Launcher | Additional qsub variables alongside INPUT and a fresh OUTPUT |
|---|---|---|
| Protected Independent with early transfer | [use_research18.pbs](ops/use_research18.pbs) | `PACKAGE=guarded,ANCHOR=explore,POLICY=strict_local_deadline` |
| Balanced Independent | [use_research18.pbs](ops/use_research18.pbs) | `PACKAGE=union,ANCHOR=protected,POLICY=union_balanced` |
| Broad Joint with fixed background | [use_stable18.pbs](ops/use_stable18.pbs) | Optional separate `REFERENCE` TSV |
| Annual update without later sign reranking | [use_updated18.pbs](ops/use_updated18.pbs) | None |

## Source and lineage

- [Fixed benchmark configuration](config/fixed.json) gives the exact later and earlier keys. [Pooled analysis](envelope/joint_cohorts18.py) and [admission selection](fixed/selected_review18.py) record the grouped analysis and sign sensitivity.
- The registry, engine and evaluation folders contain the reviewed axis, representation builders, learned proposals, protected ordering, library methods and matched controls. The [full axis](registry/full_axis.py) is distinct from the frozen legacy axis.
- The [annual update](renewal/live18.py), [response service](residual/response_api18.py) and [Joint application](community/predict18.py) implement the validated later workflow. The [multi-library adapter](evaluation_extension/library_extension.py) is experimental.
- The rolling, period, arena, relation and crossed folders contain temporal controls, widened retrieval, relational preparation and double-cold models. Read [the continuation](CONTINUE.md) before using them.
- [Source hashes](evidence/source.json) identify the selected modules, including native sources. [Aggregate evidence](evidence/aggregate.json) contains no per-molecule records. Preserve line endings and original source hashes when reproducing a sealed version.

The import layout mirrors the experiment directories. Worker releases set the release root and its `engine` directory on `PYTHONPATH`, then the frozen AIGIS source. Individual training workers also depend on separately staged data, modules and release-specific pins. The full protected source snapshot and PBS specification ledger are the authority for exact historical reruns. Some active jobs intentionally use older immutable revisions. Never substitute the latest module into an in-flight release.
