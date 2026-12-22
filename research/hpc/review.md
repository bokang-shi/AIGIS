# Run and recover the two-bank review

[Architecture](../../docs/architecture.md) · [Development comparison](../../docs/pre-proteome.md) · [PBS setup](README.md)

The Git tag `pre-proteome-20261222` identifies the implementation and aggregate development evidence. A trusted private checkpoint supplies fitted models and reference records. The score replay requires NumPy and SciPy in a Python 3.11 environment. Fresh SMILES inference also needs the [full environment and separate nomination interpreter](README.md), native extensions, CUDA, model files and ligand libraries.

## Choose the entry point

| Task | Input | Output |
| --- | --- | --- |
| Reproduce the final order | Frozen review index, fitted score panels, prior order and, for Joint Prediction, matching library data | Ordered catalogue IDs with an optional digest check |
| Rescore candidates | Fold-specific model index, two aligned 48-column candidate feature dictionaries and the packed molecule | An `Evidence` object for either prediction mode |
| Predict one new SMILES | Full predictor assets, one adapted manifest and an optional panel model index for the same fold | Ten ranked target records |
| Recover the original predictor | Original manifest, memory, competition, witness and local scorer | The original single-bank path |

For a benchmark replay keep the fold-matched predictions. For a new query choose one fitted configuration explicitly. A single held-out fold cannot reproduce a pooled multi-fold benchmark.

## Storage layout

Put `WORK`, `AIGIS_RESULTS` and each model collection on persistent storage. Store a trusted copy of the review index and its SHA-256 digest with the source revision. Keep the original root layout, including relative paths to shared model files. A small index alone is insufficient for recovery.

| Persistent project area | Contents |
| --- | --- |
| `AIGIS/` | Checkout at the checkpoint tag. Keep older checkouts available for recovery. |
| `resources/` and fitted model directories | Input registry, graph descriptors, ligand records, trained parameters, both bank manifests, all fold exclusions and head settings |
| `checkpoint/` | Fold review indexes, outcome-free score and order packets, molecular views, original and revised predictions, verification records |
| `runs/` | Job logs, job IDs, resource requests, fit histories, resumption state, benchmark summaries and final hashes |
| Separate restricted evaluation area | Query outcomes and split definitions, outside the inference packet |

Use `AIGIS_SCRATCH` or `EPHEMERAL` for temporary files and regenerable caches. A compute node must be able to read every input without the submitting laptop, a tunnel or a live SSH session. Check quotas before a campaign. Confirm that a second backup exists for irreplaceable material before retiring any copy.

## Replay an existing order

Follow the [environment setup](README.md), then choose an index from your authorised checkpoint. Log in and submit from a persistent job directory. Supply a site setup script via `AIGIS_SETUP` if the interpreter requires modules. If you set one, add its name to the exported variables. Keep the source and results variables consistent in that script.

```bash
export WORK="$HOME/aigis/project"
export AIGIS_SOURCE="$WORK/AIGIS" AIGIS_RESULTS="$WORK/runs"
export AIGIS_REVIEW_PYTHON="$WORK/fit/bin/python"
export REVIEW_INDEX="$WORK/checkpoint/replay/independent.json"
mkdir -p "$WORK/jobs"
cd "$WORK/jobs"
qsub -v WORK,AIGIS_SOURCE,AIGIS_RESULTS,AIGIS_REVIEW_PYTHON,REVIEW_INDEX "$AIGIS_SOURCE/research/hpc/review.pbs"
```

The [template](review.pbs) runs [research.phase17.review](../phase17/review.py). It writes `review.log`, `input.sha256`, `ranking.npz` and `output.sha256` to a job-specific directory. A partial output has no completion status. After PBS reports success, check the output checksum and the digest printed by the runner. The latter covers the row-major target IDs as little-endian signed 32-bit integers. NPZ container hashes can differ across packaging environments.

A version 1 JSON index requires `mode` equal to `independent` or `joint`. Each of `scores` and `orders`, plus `views` in joint mode, is an object with a relative `file` and hexadecimal `sha256`. Supply `expected` for an exact replay of a known order. Use only trusted indexes. Preserve the same query order in every array.

| File | Required arrays |
| --- | --- |
| Scores | Boolean `eligible` mask on the catalogue, `ids` and `full_ids` shaped [N,48], `similarity` shaped [N,1] and the named score arrays below |
| Independent orders | `prior` shaped [N,10], containing the previous final target order |
| Joint orders | `prior` and `alternative` shaped [N,10] from the same pair of policies, plus integer library IDs `groups` shaped [N] |
| Joint views | `packed` shaped [N,5,256] as uint8, `graph` shaped [N,2048], `language` shaped [N,768]. An optional `fold` vector checks library boundaries. |

The [file reader](../phase17/review.py) expects the following [N,48] keys. Prefix each name with its row's prefix. All columns follow `ids` except for `full_`, which follows `full_ids`. The native utility scores have already been centred at rank ten. The weakness margins, pair heads and fusion heads are raw. Similarity is the larger of the adapted panel's two leading reference similarities, `simW` and `simG`.

| Prefix | Names |
| --- | --- |
| `adapted_` | `attention`, `tail`, `recall`, `coverage`, `weak_margin`, `selectivity` |
| `full_` | `set`, `admission`, `weak_margin`, `selectivity`, `distance` |
| `fusion_` | `active`, `observed`, `response`, `weak`, `rank`, `selective`, `lower` |
| `pairs_` | `first`, `tail` |

For Joint Prediction, keep the library partition fixed. Splitting one library into arbitrary batches changes its neighbours. The common earlier cohort bypasses the review and is reattached only for the pooled benchmark. No outcome arrays belong in the replay files.

### Recompute a fitted fold

For the recorded weight reload, the fitting environment used Python 3.11, NumPy 1.26.4, PyTorch 2.9.1 and LightGBM 4.6.0. Use the stored held-out candidate features in their original order and match both banks on query ID. Set `torch.set_float32_matmul_precision("high")`, use four threads and score on one L40S in consecutive batches of 256 queries within each fold. Use the final short batch as is. Pass each batch's prior ten identifiers to `Evidence.independent` and compare ordered IDs after restoring the query order. The [benchmark](../../docs/pre-proteome.md#verification-and-interpretation) records the GPU and CPU checks separately.

## Fresh Independent Prediction

Run this example on an allocated GPU with the [full inference setup](README.md). Each name below is a path from the private asset registry. Use a consistent excluded fold for the two bank manifests, the competition heads and the fitted review. Choose the local fit appropriate for fresh queries. The supported example uses `fold=-1` for the local correction.

```python
from aigis.phase17.competition import Challenge
from aigis.phase17.stacked import Predictor

def setup(paths):
    predictor = Predictor(
        paths["resources"], paths["adapted"], device="cuda:0",
        w_cache=paths["graph_cache"], threads=3,
    )
    predictor.with_memory(
        paths["development"], paths["measured"],
        competition=Challenge.load(paths["competition"]),
    )
    predictor.with_witness(paths["witness"])
    predictor.with_local(paths["forests"], paths["local_coefficients"], fold=-1)
    return predictor

def compare(paths, smiles):
    predictor = setup(paths)
    original = predictor.predict(smiles)
    predictor.with_refinement(paths["panels"], paths["development"], paths["measured"])
    reviewed = predictor.predict(smiles)
    predictor.without_refinement()
    assert [t["protein_index"] for t in original] == [
        t["protein_index"] for t in predictor.predict(smiles)
    ]
    return original, reviewed
```

`panels` points to a version 1 JSON file. It stores `fold`, `pair_fields` in fitted order, `tree_mix` by tree family and a `files` dictionary of relative filenames and hashes. See [PanelModels](../../src/aigis/phase17/panel_models.py) for the loader. Its 24 entries cover two original bank manifests, the eight-channel protein relation tensor, six neural fits, six selectivity trees, seven fusion trees and two pairwise trees. The main manifests also reference additional assets. Preserve all of them. For direct feature scoring, call `PanelModels.score` with the two ID axes, dictionaries returned by `competition.columns` using the fitted column names, packed fingerprints and a Boolean eligibility mask.

**Choosing the review.** Use the fitted two-bank order for a replay of the retained weights. When retraining, begin with admission alone. Pass `rerank=False` to `with_refinement` or `Evidence.independent` to preserve the original first five targets and their order. For file replay set `"rerank": false` in an independent index with its own expected digest. The original predictor remains available without any review.

The original output fields remain available. Read the final rank directly. `entry` and `priority` describe the selected target's adapted evidence. A newly admitted target may lack a pre-dose rank. Joint Prediction uses the [evidence interface](../../src/aigis/phase17/refinement.py) with paired existing library orders. The single-query example performs Independent Prediction only.

## Recovery checks

1. Restore the exact source revision, relative asset tree, Python environments and native libraries. Verify all file hashes from an independently retained manifest. Rebuild temporary caches from the corresponding data release.
2. Replay the original adapted manifest before enabling the review. Check the ten identifiers, order, eligibility and repeated-query stability. Test switching the review off.
3. Verify the saved-score digest for each mode. Use the stored query order, eligibility mask, library partition and unchanged earlier cohort when computing metrics. Record hardware, precision and the number of changed positions when recomputing neural scores.
4. Run `python -m unittest discover -s tests -p "test_phase17_refinement.py"` and `python -m unittest discover -s tests -p "test_phase17_review_files.py"`. The synthetic fixtures need no research data. Run `python -m unittest discover -s tests -p "test_pre_proteome_results.py"` to check the pooled denominators, fold changes and entry counts in the aggregate evidence.
5. Keep older checkpoints read-only. Start a new results directory for a different catalogue, model recipe, split or library. Never use a missing scratch file as a reason to refit a completed model before checking the persistent record.
