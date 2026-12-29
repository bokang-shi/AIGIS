# Reproduce the reciprocal AIGIS calibration

[Method](RECIPROCAL.md) · [Decision and coverage rules](COVERAGE.md) · [Held-protein evidence](../../evidence/f5_receptor/komet/reciprocal/README.md)

This is a standalone AIGIS-only study. It shares the historical H forecasts, data checks and decision conventions with the [F5 calibration replay](../support/RESAMPLING.md). No Komet protein representation, fitted state or matched forecast enters the new models. The archived historical Komet score is needed only for head-to-head evaluation. The separate matched Komet and externally assisted studies need not be run first.

## Prerequisites

Use the existing private environment and bindings from the [reference assignment study](README.md) through `guard_bindings.py compare`. Verify those inputs first. They include the two held assignment vectors, both sets of underlying H forecasts and the role-checked support summaries. The raw exclusion and hash proof additionally uses the original 70 files in the historical roles archive and the frozen chemical and receptor similarities. The study uses the same Python 3.11, NumPy, LightGBM and single-thread settings. Preserve LF in the source files.

Choose a private `F5_KM` root outside the source directory, with a fresh `reciprocal` subdirectory name. The three protected fitted inputs in `F5_KM_ARCHIVE/reciprocal` are `design.json`, `receipt.json` and `predictions.npz`. Their numerical and provenance digests are in [reciprocal_archive.json](reciprocal_archive.json). Do not place them in the checkout. The 375 fitted models are optional for score restoration.

```sh
export F5_KM="$PRIVATE/receiver-replay"
export F5_KM_ARCHIVE="$PRIVATE/durable-score-archive"
mkdir "$F5_KM"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1
unset F5_NEW_FITS F5_REVIEW
python -B reciprocal_audit22.py sources
python -B test_reciprocal22.py
python -B reciprocal_audit22.py install
python -B reciprocal_issue22.py
python -B reciprocal_audit22.py scores
```

The proof binds all 400 receiving and donor combinations to the two intended held banks. It independently recomputes four support summaries on four selected records in each of two banks per context for 12,800 comparisons. It also checks the objective gradients by finite differences, swaps bank order, fits and reloads 15 artificial-outcome models and replays the interrupted-write boundary. The forecasting step checks each archived score and commits the full 15-method decision packet before assessment. The new receipt digest differs from its parent because it binds the local replay.

To retrain the 375 estimators on CPU, substitute `python -B reciprocal_train22.py` for the `install` command. Completed method and cell receipts are checked on restart. The trainer calls each frozen base model through stored scores. It does not need to refit the base networks. Changing the fitting environment can alter floating-point predictions. Preserve the new manifests and use the fresh seal. Only the archived numerical path is expected to satisfy exact comparison checks.

## Read the same retrospective panel

Read only the existing F5 development file. The reader verifies its digest, molecular and receptor order, counts and shared identities against the frozen score axis. It accepts no new evaluation set.

```sh
pin=$(python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$F5_KM/reciprocal/locked/lock.json")
export F5_REVIEW="$PRIVATE/reviewed-F5"
python -B reciprocal_review22.py public --seal "$pin"
python -B reciprocal_review22.py intervals --seal "$pin"
python -B reciprocal_audit_data22.py --seal "$pin"
unset F5_REVIEW
python -B reciprocal_audit22.py tables
```

The main paired workload checks use 4,096 crossed molecular-connectivity and receptor draws. The additional exposure analysis computes the same contrasts over a wider set of budgets and reports strict cold subsets. It was specified after the main assessment. Its curves must agree exactly with the three original budgets. Shared calibration and reference rows are explicitly counted. The aggregate evidence packet and these methods contain no protected molecular identities, individual outcomes, private file paths or fitted weights.

The [source record](reciprocal_sources.json) binds every file, including the earlier common F5 threshold, opportunity and statistical helpers used in this study. The standalone `reciprocal_common22.py` and `reciprocal_rates22.py` contain only those dependencies. The heavier forecast combination experiments use their own score locks and remain separate.
