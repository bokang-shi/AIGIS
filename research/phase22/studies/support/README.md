# F5 • Neural support, report contrast and early recovery

Three inductive experiments ask whether AIGIS can improve selection under the same workload on BioSNAP’s previously reviewed held-protein development split. Each study excludes every query receptor from every fit and source reference. A chemical structure may recur. The controls supplied by BioSNAP are sampled non-reports. These data do not establish biochemical inactivity.

[Read the results](../../evidence/f5_receptor/support/README.md) alongside the [earlier omissions](../family/README.md) and [reference estimators](../f5/README.md).

| Directory | Intervention | Training |
| --- | --- | --- |
| `directA` | [Attend to earlier reported and sampled examples](SUPPORT.md) | 25 receptor omissions × 2 objectives × 3 starts. Each fit uses 18,600 training pairs. |
| `densityA` | [Learn a bilinear relation across molecular and receptor landmarks](DENSITY.md) | The same 150-fit design. One objective adds two exact positive-only conditional normalisers over the fitting panel. |
| `rankA` | [Fit corrections on strictly omitted inner forecasts](RANK.md) | Reuse 750 frozen inner fits. Fit 375 additional residual models, with one full set of 18,600 cross-fitted records per outer block. |

A fourth analysis [characterises the roles of receptor support](CONFIDENCE.md). It uses the existing forecasts, fixed discount rules and an exact decomposition of changes in precision. It adds no fitted classifier. The confidence replay follows the `directA` lock. A fifth analysis [tests corroboration across independent receptor groups](CORROBORATION.md). It uses the earlier H forecasts and new training-only evidence matrices. Its lock separates selection on grouped validation data from score-family sensitivity checks. For the subsequent 960 correction fits and 3,840-model repeat, follow [the optional calibration supplement](RESAMPLING.md) after this replay.

All 19,375 training outcomes stay separate from the 2,768 validation and 5,340 assessment outcomes. The validation score applies its own highest threshold maximising Matthews correlation, including complete tied blocks. The principal classifiers are separate from the retrospectively specified 1,629-call comparison and the label-dependent minimum effort to recover 1,540 reports. No separate independent panel is read.

## Inputs and execution

Use Python 3.11 with assertions enabled and LF line endings. Read [the F5 environment pins](../f5/requirements.txt) for the decision replay. The archived neural fits used CPU PyTorch 2.9.1, NumPy 2.4.6 and four threads per worker. The ranking corrections used CPU LightGBM 4.6.0 with the earlier matching NumPy runtime. The archived readouts used NumPy 1.26.4. Fresh training on different machines may change numerical scores. The testable reference is each protected decision vector and aggregate result.

1. Preserve the sibling `f5` and `family` source trees. Use `F5_STUDY` or `F5_FAMILY_CODE` to override their locations if necessary. [sources.json](sources.json) gives original and released program digests, plus exact sibling manifest digests. The sibling verifier checks transitive dependencies.
2. First complete the [family archive replay](../family/README.md#replay-archived-margins). Keep the original `F5_CORE`, `F5_CACHE`, `F5_FAMILY` and `F5_REPLAY` bindings. The earlier training materials, frozen A, H and D anchors, and complete `nearA` locked forecasts are required. The top-level reproducibility check expects the original `nearA` source bank. This comparison is intentionally anchored to those specific earlier fits.
3. Bind a protected `F5_SUPPORT` root containing the `directA`, `densityA` and `rankA` directories listed in [bindings.json](bindings.json). No private labels, pair scores, model weights, caller identities or scheduler settings ship here. Each directory requires only its design, assignment, score archive and receipt for the replay.
4. Set `F5_SUPPORT_REPLAY` to a new empty output path outside the source, earlier replay and private input trees. Run in this source directory. The following Bash commands assume an authorised private root.

```sh
export F5_SUPPORT="$PRIVATE/support"
export F5_SUPPORT_REPLAY="$PRIVATE/replay-support"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset F5_REVIEW F5_NEW_FITS
python -B support_bindings.py verify
python -B support_bindings.py archive
python -B locks_support22.py
python -B locks_density22.py
python -B locks_rank22.py
python -B locks_confidence22.py
python -B evidence_pair22.py
python -B locks_pair22.py
python -B support_bindings.py compare
```

The new seal includes the portable source hashes. Its digest differs from the original by design. The checks compare all numerical payloads, forecasting roles and cutoffs. Use the new local seal for each review.

```sh
export F5_REVIEW="$PRIVATE/reviewed-F5"
seal() {
    python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' \
        "$F5_SUPPORT_REPLAY/$1/locked/lock.json"
}
direct=$(seal directA)
density=$(seal densityA)
rank=$(seal rankA)
confidence=$(seal confidenceA)
corroborated=$(seal corroboratedA)
python -B review_support22.py --seal "$direct"
python -B review_density22.py --seal "$density"
python -B review_rank22.py --seal "$rank"
python -B review_support22.py --seal "$direct" --bootstrap
python -B review_density22.py --seal "$density" --bootstrap
python -B review_rank22.py --seal "$rank" --bootstrap
python -B partial_rank22.py --seal "$rank"
python -B review_confidence22.py --seal "$confidence"
python -B review_confidence22.py --seal "$confidence" --bootstrap
python -B profile_confidence22.py --seal "$confidence"
python -B review_pair22.py --seal "$corroborated"
python -B review_pair22.py --seal "$corroborated" --bootstrap
python -B support_bindings.py tables
```

The sole authorised review file has the historical digest specified in the F5 materials. Never substitute an independent challenge. The review scripts validate the original row identities and order. The `partial` tables integrate the empirical held-protein ROC up to a fixed sampled-selection fraction, with linear interpolation inside score ties. The endpoint includes all available reports before another sampled pair is required. This differs from applying the actual classifier threshold.

For the retrospective `matched.tsv` yield table only, the historical writer assigned some additional methods the generic role of an earlier control. Published copies use their own `metrics.tsv` role. No method name, denominator or measurement changes. To regenerate a published copy, use `python -B checked_roles22.py "$F5_SUPPORT_REPLAY/densityA/public" "$PRIVATE/density-matched.tsv"` with the corresponding study path. The evidence manifest records both hashes and the number of labels corrected.

## Independent checks

```sh
unset F5_REVIEW F5_NEW_FITS
export CUDA_VISIBLE_DEVICES=-1
python -B check_support22.py --torch
python -B proof_staging22.py
python -B proof_density22.py
python -B proof_rank22.py
python -B proof_lock22.py
python -B proof_dual_lock22.py
```

The first command runs on synthetic data. The remaining checks also use the authorised assignment, model or training-material bindings. They test deliberate ties, omissions, deletion of unrelated inputs, exact checkpoint recovery, the conditional normalisation against explicit softmax and the ordered-loss gradients against dense sums and finite differences. `proof_mini22.py` separately reconstructs the density penalty pilot using only original training outcomes and the protected core matrices. Run the pilot in an allocation with sufficient memory.

## Optional retraining in a scheduled CPU allocation

Use only under a new, protected output root. `F5_FAMILY/materialsA` is required by all workers. The rank study additionally requires the complete frozen `F5_FAMILY/nearA/fits` archive, including its individual per-cell records and 750 relevant inner boosters. Keep the matching package versions. The following uses the existing signed training-only packet. Each worker reconstructs the protected kernels in its own temporary directory. Use a private temporary filesystem with adequate room.

```sh
unset F5_REVIEW
export F5_NEW_FITS=1
export F5_SUPPORT="$PRIVATE/new-inductive-fits"
export F5_SUPPORT_REPLAY="$PRIVATE/new-inductive-replay"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for method in support density rank
do
    driver="driver_${method}22.py"
    python -B "$driver" prepare
    for slot in 0 1 2 3 4
    do
        python -B "$driver" worker --slot "$slot"
    done
    python -B "$driver" combine
done
```

The worker commands are independent within a study. Use up to five concurrent workers in an appropriately sized allocation. The sequential form above requires one worker’s resources at a time. If interrupted, repeat the unfinished worker under unchanged settings. The neural runs keep transient optimizer checkpoints until each final model has reloaded successfully. The ranking study checks every archived outer margin before trusting the inner forecasts. Keep new runs separate. The `archive`, `compare` and `tables` checks intentionally target the archived payloads. Their byte comparisons need not match a fresh fit. A new decision replay can retain `F5_NEW_FITS=1` and use the same lock commands against the fresh material, followed by its own review seals.
