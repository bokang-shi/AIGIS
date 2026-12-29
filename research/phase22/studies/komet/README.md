# Reference choice and workload on the F5 held-protein development panel

These experiments use the frozen forecasts from the [support and calibration replay](../support/RESAMPLING.md). They add no new biological data or models. [Results and effect sizes](../../evidence/f5_receptor/komet/README.md) cover the historical Komet comparison and both AIGIS receptor omission partitions. See [BANKS.md](BANKS.md) for the exact ordering and call-count decomposition, and [ROUTE.md](ROUTE.md) for receptor assignment. These are studies of the previously reviewed development panel. No independent evaluation is eligible.

## Reproduce the 48 predictions and thresholds

First complete the score steps in the [support calibration instructions](../support/RESAMPLING.md) through `guard_bindings.py compare`. In particular, the four archived source files for the first correction and the two for its repeat must remain available. Retain the private bindings for `F5_CORE`, `F5_HISTORY`, `F5_OUTPUT`, `F5_CACHE`, `F5_FAMILY`, `F5_REPLAY`, `F5_SUPPORT` and `F5_SUPPORT_REPLAY` from the earlier replay. The public method folders `f5`, `family`, `support` and `komet` normally sit beside each other. Optional `F5_SUPPORT_CODE` overrides the path to the support folder.

Use Python 3.11 with assertions enabled, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.2.0 and LightGBM 4.6.0. Preserve LF source line endings for byte checks. Run in this source folder. Set `PRIVATE` to an authorised location outside the repository. The new `F5_KM` path must be empty, outside the earlier material and result trees.

```sh
export F5_KM="$PRIVATE/replay-komet"
mkdir "$F5_KM"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW F5_NEW_FITS
python -B precision_audit22.py sources
python -B proof_impact22.py
python -B locks_routekm22.py
python -B precision_audit22.py scores
```

The miniature check reconstructs 200 weighted rankings with ties, then tests pure changes of ordering and of budget. The route script uses 30 reference choices and 18 existing controls. It writes decisions and thresholds before assessment outcomes are available. The audit verifies every scored array against its original digest. The lock itself includes the upstream replay provenance. Its digest can therefore change when the numerical payload is identical.

## Reproduce the 19 aggregate tables

The only eligible assessment binding is the same historical F5 BioSNAP held-protein file as in the earlier studies. The review scripts check the exact bytes and order before use. Pass the local seals from the preceding steps. Keep original outputs read-only. Each writer expects its destination subdirectory to be absent.

```sh
seal() {
    python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"
}
route=$(seal "$F5_KM/route/locked/lock.json")
repeat=$(seal "$F5_SUPPORT_REPLAY/guardRepeatA/locked/lock.json")
export F5_REVIEW="$PRIVATE/reviewed-F5"
python -B review_routekm22.py --seal "$route"
python -B route_random22.py --seal "$route"
python -B bank_impact22.py --seal "$repeat"
python -B review_routekm22.py --seal "$route" --bootstrap
unset F5_REVIEW
python -B precision_audit22.py tables
```

The tables retain all arms in each analysis. The ordering and volume comparisons share call counts recalculated in each bootstrap draw. The fixed-workload sensitivity check instead uses constant absolute counts. Omission assignments made at prediction depend only on protein features. Panel frequency enters the retrospective randomisation strata, with every assignment count held fixed within each stratum.

The source manifest contains exact SHA-256 values for this packet and its sibling dependencies. The numerical check file records digest values only. None of the private outcomes, per-pair scores, weights or original competitor software is distributed here. `km_sources22.py` and `controls_km22.py` contain shared definitions for follow-up comparisons. Their additional training entry points are outside the historical procedure above.
