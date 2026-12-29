# Forecast averaging and conditional regularization

[Question and fixed comparisons](SHRINK.md) · [Results](../../../../evidence/km_graph/exact/shrink/README.md) · [Earlier intervention](../rotations/README.md) · [Digest ledger](evidence.json)

The earlier study perturbed the training receptor catalogue in a subspace orthogonal to historical assay exposure and sequence features. One average of eight such forecasts ranked BioSNAP pairs better than a single undisturbed fit. This supplement asks how much of that difference follows from averaging and whether a related interaction score adds value to a strong neural reference.

## Verify and reproduce

Use Python 3.11 and an LF checkout. From `research/phase22/studies/km_graph` run

```sh
python -B exact/check_exact22.py public
python -B exact/rotations/check_rotations22.py public
python -B exact/shrink/check_shrink22.py public
```

The third script checks 24 aggregate tables and recomputes two derived sensitivity tables. It reconstructs the mean of the eight individual ranking metrics from the component scores, checks the squared-error decomposition, verifies the paired-effect arithmetic and confirms that an additive model ties on every closed preference cycle. On an authorized worker, `python -B exact/shrink/check_shrink22.py private` also hashes every protected role receipt, model and report file from this study.

For a scientific replay use a scheduled CPU job. Install the same private dependencies, input digests, original model directories and scratch forecast tables as [the rotation study](../rotations/README.md), including its `rotateA` and `rotateReadA` outputs. Operate on a compatible writable copy of the layout and leave the originals intact. The two cohorts were already exposed in development. No independent challenge is required.

```sh
set -eu
export PYTHONPATH="$PWD/exact/rotations:$PWD/exact:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW
tool=exact/shrink
python -B "$tool/shrink22.py" bindingdb --test
python -B "$tool/test_shrink22.py"
for tag in bindingdb biosnap
do
    pins=$(python -B -c '
import json, sys
entry = json.load(open(sys.argv[1]))["review"][sys.argv[2]]
print(*(entry["earlier"][k] for k in ("source", "original", "previous", "context")))
' "$tool/evidence.json" "$tag")
    set -- $pins
    python -B "$tool/shrink22.py" "$tag" --source "$1" --series shrinkA
    pin=$(python -B -c '
import hashlib, pathlib, sys
print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())
' "$XXII/results/km_graph/shrinkA/$tag/issued.json")
    python -B "$tool/shrink_read22.py" "$tag" --series shrinkA --pin "$pin" \
        --source "$1" --original "$2" --previous "$3" --context "$4" --output shrinkReadA
done
```

The model receipt binds the training and application indices, eligible training labels, previous fit, stage design, forecast digests and every coefficient-vector digest. The compact per-role archive stores the fixed projection coefficients, training landmarks, all eight molecular samples and the eligible cycle-row index. Remaining comparison weights and forecast matrices can be regenerated. The audit also checks holdout exclusions, all draw addresses and the inherited controlled forecasts.

The synthetic tests independently enumerate a tiny set of pairs for the rank loss, verify the solver against the explicit normal equations, test singleton and duplicate queries, exercise the save-and-resume path and invert held labels before a complete refit. Floating-point eigenspaces can differ on a new numerical stack. Preserve fresh receipts and compare metrics if exact hashes differ. The verifier for the original private archive is intentionally strict.

## Model interpretation

The eligible molecular landmark pool contains the role’s distinct historical compounds. A draw samples 64 slots with replacement. The same slots are used for all five receptor variants. The variant `original` uses the six original catalogue panels. `projected` removes the part orthogonal to the sequence and exposure columns inside each rotatable availability group. `rotated` uses the original seeded residual quarter-turn. `sequence` uses the six sequence panels and `joined` uses all twelve panels. Each projection acts on the historical bank only. All variants retain the original receiving representations. The fixed controls retain the initial molecular landmarks.

`cycle` reuses exact product-kernel regression on the subspace of eligible historical sign changes. `surface` learns on all eligible training records and retains up to 18 components on each endpoint axis. It fits a constant, 36 main effects and 324 cross-products in the full design. The matched `additive` comparator drops the cross-products and refits the rest. `increment` is surface minus additive. It contains both the interaction and the associated change in refitted main effects.

For the surface and additive fits the objective puts half the weight on ordinary squared error and a quarter on each of two within-axis ranking losses. For a mixed endpoint with positive rows P and other rows N, its loss is the mean of `(f(p) − f(n) − 1)²` over the Cartesian product P × N. Each mixed endpoint has one vote in its axis. The implementation expands the within-class sums and the outer product of the two mean feature vectors, avoiding explicit pair construction. The ridge penalty excludes the intercept. The [plan](SHRINK.md) gives the precise multiplier.

In `alternatives.tsv` a suffix from `_0` through `_7` denotes a molecular draw. The plain row scores the mean forecast across draws. `_fixed` retains the original molecular landmarks. The earlier `catalogue_conditional` uses eight receptor rotations with the molecular landmarks unchanged. `_change` subtracts the mean score for `original`. The `add_` and `unit_` columns add one quarter or one times the indicated signal to the existing neural forecast. They are never used to train the upstream branch.

`functional` denotes the earlier domain, molecular-function and pathway model. `physical` uses the physical-relation panel. `seq_` prefixes add the six sequence panels. These previously issued controls were included at audit time to expose stronger context. They remain single fits using the earlier landmark draw.

The `partitions.tsv` table averages each of 13 paired contrasts across the four cells sharing one omitted chemical partition, then repeats the calculation for protein partitions. Axis orientation is inferred from the original group and identity membership separately in each allocation. Each panel has 24 partitions per axis. `stability.tsv` gives their mean, median, minimum, maximum, number of positive changes and average after dropping the single strongest partition. These 24 values reuse the same records across allocations. Their ranges describe robustness, not sampling uncertainty.

The derived `landmarks.tsv` table arranges the four catalogue-only product results under two interventions. One either keeps the original molecular landmarks or averages over the eight new draws. One either retains the original training protein coordinates or averages the eight preassigned quarter-turns. When both interventions are active, draw j uses rotation j. There are eight paired fits, not all 64 combinations. The interaction is the rotation effect under new molecular draws minus its effect at fixed molecular landmarks. Its conservative 95% compatibility interval adds and subtracts `z × (SE_draws + SE_fixed)`. The normal quantile `z` uses upper tail .05/(4m), where m = 1 or 12. This is a Bonferroni bound on both component intervals across one or twelve reported contrasts. The interaction concerns the ranking metric. It cannot determine the molecular mechanism.

The derived `corrections.tsv` table gives paired changes over the unmodified Phase XX comparator. It includes 26 quarter steps, 11 unit steps and two earlier quarter-step controls on each panel. Report all six ranking metrics for both panels. The resulting 468 normal intervals use the published paired standard errors and a two-sided Bonferroni bound with family level 0.05. In this table `without_best` drops the strongest of six **allocations**. This differs from the 24-partition stability calculation. The broad sensitivity was specified after choosing the family of methods and before the new fit results were read. It does not account for model selection across the full programme. The data derive solely from the two panels' four archived score tables per panel. No extra predictions are needed.

The `dispersion.tsv` table separates the mean metric of eight fits from the metric of their mean forecast. Score variance is averaged over receiving records within each held cell, then over cells. For the error decomposition only, the signed cycle and increment forecasts have a fixed 0.5 offset. The surface and additive fits use their native response scale. The squared errors are numerical checks on averaging. They are not probability calibration estimates.
