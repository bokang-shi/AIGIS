# C2 · Reporting breadth and a fixed set of ten

This historical comparison uses the broad ChEMBL D resource. A common set of 862,077 training structures and 1,639,867 associations supports seven PPB3 refits and a separate AIGIS training programme. The eligible universe contains 8,336 targets, including nonhuman and nonprotein entries. Count retrieved records and distinguish those from confirmed pharmacological assays.

## Reproducible checks

The [public record](../../evidence/c2/README.md) includes the protocol, primary reporting shift, denominators, retained alternatives, subgroup results and paired estimates. The [neural study](../../evidence/c2/BREADTH.md) defines the choice of primary policy before the common application read. An earlier 100-drug comparison had already been inspected.

The three training architectures and a deterministic recovery test are self-contained with PyTorch and NumPy. Use Python 3.11 and a CPU build of PyTorch 2.6 or later. Supply a new working directory for the second command. It simulates a failure after epoch 10, then checks the completed states, predictions and audit.

```sh
python -B candidate_set22.py --prove
python -B check_set22.py temporary-model-check
```

## Authorised replication

Ordinary software installation requires none of these private assets. For replication, restore the historical study tree. Copy the scripts together to its `phase22_2026-12-29/clean100` directory and set `AIGIS_ROOT` to the separate runtime root. The sibling Phase XX mixed-study scripts and the Phase XVII panel reader must match the source guards in `core22.py`. The retained source record documents the sole portability change requiring an explicit data root. The companion readers require SciPy, LightGBM 4.6.0 and threadpoolctl.

Use `set_packet22.py` to prepare 24 fixed candidates per molecule and the guarded development folds. The training archive contains neither application outcomes nor competitor outputs. Submit the following to CPU batch workers, once per role from 0 through 4. The original execution ran all five roles concurrently at four threads each.

```sh
DIGEST=9001f9255e0cb76b7aa51cd27d63a4d54171a1c9351dd4cb93d0ebd56e456fd7
python -B candidate_set22.py --data packet.npz --digest "$DIGEST" --out models --threads 4 --roles "$ROLE"
```

Run the audit only after the five roles complete.

```sh
python -B candidate_set22.py --data packet.npz --digest "$DIGEST" --out models --threads 4 --audit
```

Keep weights, molecular inputs, row-level forecasts and model recovery files in private storage. The original 45-model audit has SHA-256 `e8b0539580e91b2051a78864957b5bba8874e170f1a3e78c896180e5d4d4cddb`. The authorised reader expects the forecast packets and audit under `results/clean100/breadthB/models` within the Phase XXII runtime folder. A regenerated archive with different bytes requires a new signed provenance chain.

The projection, pairwise and set-based experiments use separate issue and review scripts. The reported comparison keeps development-selected, declared primary and post-hoc choices distinct. The direct comparison with PPB3 is in [reporting/paired.tsv](../../evidence/c2/reporting/paired.tsv). Use [the full results](../../evidence/c2/RESULTS.md) to reconcile the sources and alternative policies.
