# Rotating catalogue residuals at a matched perturbation size

[Plan and constraints](ROTATE.md) · [Aggregate results](../../../../evidence/km_graph/exact/rotations/README.md) · [Inherited exact-product study](../README.md) · [Forecast receipts](evidence.json)

These programs probe an interaction learner on two development panels. They do not select a model, alter any current predictor or provide an operational target scorer. The public check needs Python 3.11 and an LF checkout. From `research/phase22/studies/km_graph` run

```sh
python -B exact/check_exact22.py public
python -B exact/rotations/check_rotations22.py public
```

The second checker verifies the source and ancestor digests, the original forecast columns and role sizes, movement statistics, paired-effect arithmetic and hashes for 20 tables. With the protected `XXII` root, a scheduled worker can also run `python -B exact/rotations/check_rotations22.py private`. This verifies fit receipts and downstream score digests against this archive. It does not regenerate fitted coefficients.

## Requirements for replay

Restore the two earlier graph studies as specified [here](../README.md), including the original `viewsA` and `viewsReadA` receipts, their protected model archives and regenerable forecasts. If scratch has expired, rebuild it using the signed source and original environment. Keep old archives immutable. Use a separate writable mirror of the same relative layout for a replay. The protected arrays contain previously used development data. The script accepts only `bindingdb` and `biosnap`.

The following commands assume a scheduled CPU allocation on Linux, the same current directory, private roots and dependencies required by the parent study. Eight draws cover five interventions on two feature sets, with two aligned controls. The forecast lock precedes the outcome read. The expensive step is solving the exact ridge systems. This study retains deterministic configuration, coefficient digests and role receipts in permanent storage. Raw forecast matrices for these synthetic controls are regenerable scratch.

```sh
set -eu
export PYTHONPATH="$PWD/exact:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export THREADS=20 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW
tool=exact/rotations
python -B "$tool/rotation22.py" bindingdb --test
for tag in bindingdb biosnap
do
    pins=$(python -B -c '
import json, sys
entry = json.load(open(sys.argv[1]))["review"][sys.argv[2]]
print(*(entry["earlier"][k] for k in ("source", "original", "context")))
' "$tool/evidence.json" "$tag")
    set -- $pins
    python -B "$tool/rotation22.py" "$tag" --source "$1" --series rotateA
    pin=$(python -B -c '
import hashlib, pathlib, sys
print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())
' "$XXII/results/km_graph/rotateA/$tag/issued.json")
    python -B "$tool/rotate_read22.py" "$tag" --series rotateA --pin "$pin" \
        --source "$1" --prior "$2" --context "$3" --output rotateReadA
done
```

A different numerical environment can change the pivoted QR basis, the seeded direction pairs or the final low bits. The private verifier checks original records. For a rerun retain new receipts separately and inspect paired metric differences. A regenerated ancestor that no longer matches its archive requires a new validated receipt chain.

## Reading the model names

- `full` contains six sequence and six catalogue landmark panels. `catalogue` contains only the latter six. `sequence` retains the original sequence-only forecast.
- `free`, `exposure` and `conditional` use quarter-turn rotations in three different residual spaces. Their controls are defined in [the design note](ROTATE.md).
- `strict` and `binned` are the original means across 12 actual permutations. The corresponding `_eight` rows use just their first eight. `strict_size` and `binned_size` are rotations targeting each matched permutation’s mobile-row displacement. The amount of change matches while the affected receptors may differ.
- A trailing integer from 0 to 7 identifies a single draw in `alternatives.tsv`. The unnumbered row scores the average of the eight forecasts. `contrast_` is the aligned forecast minus that mean. `add_` applies one quarter of the contrast to the historical comparator.
- `turnover.tsv` sums counts and squared norms over 96 training intersections per draw. `high` counts mobile appearances at receptors meeting the training-degree 90th percentile including ties. `change`, `total` and `target` are unnormalized sums of squared displacements, starting norms and target displacements, respectively. `matched` is informative for size-matched controls only. `cov`, `mean`, `trend`, `cross` and `norm_error` are maximum absolute discrepancies over intersections. `angle` is in radians, averaged across intersections.
- In `comparisons.tsv` the effect is method minus reference. To read the aligned advantage against each rotation, reverse the effect and exchange and negate both bounds. Other columns follow the [parent definitions](../README.md).
