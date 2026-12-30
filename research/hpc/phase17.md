# Grouped multiview and protein refits

The six full molecular fits completed on the grouped development cohort. Preserve their manifests alongside the adapted reference. See [benchmark results](../../docs/pre-proteome.md) and [two-bank review and replay](review.md). The [original expansion plan](https://github.com/bokang-shi/AIGIS/blob/v1.0.0/docs/proteome-plan.md) describes the scope at this stage.

Use the environments and private resource tree in the [Imperial runbook](README.md).
Run from the repository root. The research commands use this checkout, including
the top-level research directory. They require NumPy, SciPy, pandas, LightGBM,
scikit-learn and CUDA PyTorch. Keep model, input and prediction files in private
project storage. There is no public data download step.

## Stage once

Set WORK to a private absolute path visible on the compute nodes. If your source
tree is elsewhere, export AIGIS_SOURCE. The accelerator is optional. Build it for
the compute nodes using the compiler supplied on the cluster.

```bash
export AIGIS_SOURCE="$PWD" AIGIS_ROOT="$WORK/resources"
export PYTHONPATH="$AIGIS_SOURCE/src:$AIGIS_SOURCE"
PY="$WORK/gpu/bin/python"
mkdir -p "$WORK/native" "$WORK/phase17/input"
export AIGIS_LOOKUP="$WORK/native/nearest.so"
g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC research/witness/nearest.cpp -o "$AIGIS_LOOKUP"
"$PY" -m aigis.phase15.resources verify "$AIGIS_ROOT" --profile training
"$PY" -m aigis.phase15.resources verify "$AIGIS_ROOT"
```

Supply the following inputs in `$WORK/phase17/input/` from the same reference registry.

| Files | Contents |
| --- | --- |
| development.npz | Packed fingerprints, graph and language features, four fold IDs, groups, eligible target mask and labelled endpoint rows |
| measured.npy, broad.npy | Ordered reference fingerprint banks, 5 rows of 256 bytes per molecule |
| graph_cache/ | Verified w_graph.npy and manifest.json |
| historical_candidates.npz | Prior development proposals, receptor graphs and support. No test data. |
| mode_1351.pt, control_1351.pt | Two historical latent-state networks |
| views_6523.pt, ablate_6523.pt | Two historical molecular attention networks |
| protein.npz | Catalogue-aligned protein descriptor rows under global_mean |
| prot0.npz, family1.npz | Development partitions for protein-disjoint and family-disjoint experiments |

If a historical candidate archive is missing, generate it on the machine with
the original development outputs. The following command rebuilds and compares
all candidate fields, positives, weak calls and graphs.

```bash
IN="$WORK/phase17/input"
"$PY" -m research.phase17.freeze --assets "$AIGIS_ROOT" --development "$IN/development.npz" --out "$IN/historical_candidates.npz"
```

## Check and schedule

```bash
"$PY" -m research.phase17.campaign check pilot
"$PY" -m research.phase17.campaign plan pilot --gpu L40S --limit 2
"$PY" -m research.phase17.campaign show pilot --stage refit --index 1
```

Only use the next line when ready to submit the pilot.

```bash
"$PY" -m research.phase17.campaign submit pilot --gpu L40S --limit 2
```

Set AIGIS_SETUP to a private Bash file if modules must be loaded on the compute
node. The array launcher uses the existing GPU environment for all stages.
Use the [GPU guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/gpu-jobs/),
[array syntax](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/array-jobs/)
and [dependency guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/job-dependencies/)
to select hardware and concurrency for your allocation.

| Mode | Fit allocation and evaluation |
| --- | --- |
| pilot | 6 molecular fits for one seed and one encoder. Rerun all downstream heads and dose ranking. |
| views | 18 molecular fits for three seeds. The six pilot fits are reusable. |
| factorial | The planned 48 cyclic fits plus 24 missing diagonal fits. Refit each of four encoder configurations and their combined ensemble. |
| induction | 2 donor-only splits × 3 seeds × 8 programme variants. Collate recipient-only metrics. |
| programmes | 24 historical fits for receptor-conditioned training, including ablations. This stage stops at trained weights. |
| ablate | 18 matched molecular fits and 36 receptor-conditioned fits. Compare molecular-only, shared assay programme and independent assay outcomes by complete downstream refitting. |

Start with pilot. Use induction in parallel when there is room. Run views, factorial
and ablate sequentially because they reuse some of the same fit paths. Set
AIGIS_FREE_GIB to a free-space floor for the underlying filesystem. Also check
your project quota separately. The default concurrency limit applies per array.

## Read and resume

The journal in `$WORK/phase17/output/MODE/submissions.jsonl` lists each submitted
PBS array. Before resubmitting, check that the previous tasks have stopped.
Run the same command to reuse completed fits and resume unfinished fits from
their last saved epoch. A later stage can be selected with `--stage render` if
all earlier stages completed. Keep input files, code, descriptor order and
fit paths unchanged when resuming. Start a new workspace for incompatible changes.

The aggregated files are `output/MODE/ARM/rankings.json` below the phase17 folder.
They include both the pre-dose and post-dose rankings for all four out-of-fold
predictions and each matched ablation. MAP@10 divides by all known positive
proteins per ligand and averages over ligands with a recorded active. Weak hits
are counted across all queries. The independent policy name refers to one
query at a time. These results are grouped development estimates.
Each `models/foldN/independent.json` index refers to trained assets by relative
path and checksum. For induction, read `output/induction/summary.json`.
