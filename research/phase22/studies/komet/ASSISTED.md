# Replaying the experimental F5 forecast combinations

The [forecast protocol](FUSION.md) and [retention definitions](COVERAGE.md) govern this extension. A Komet-assisted prediction uses external model information and belongs in a separate comparison from AIGIS-only predictions. The self-only branch consumes just the two AIGIS objectives and their historical receptor similarities. The replica control duplicates the original 29 AIGIS features. Dual substitutes the 29 Komet fields for that duplicate. These controls keep the AIGIS correction offset fixed.

## From signed margins to controls

First follow the [matched experiment](MATCHED.md) through its first decision and transfer locks. Preserve the same private roots and Python 3.11 scoring dependencies. The archived `F5_KM_ARCHIVE` directory needs the five `experts/models` packets from [fusion_archive.json](fusion_archive.json). Each packet contains its original design, corrections and receipt. Neither the repository nor the checker requires any per-row information in public storage.

The readout is separate from the base locks. Use an empty `experts` subtree inside the protected scoring root, preserving the earlier locks. Keep the review binding absent through all the numerical checks. Run these commands in the study folder.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW F5_NEW_FITS
python -B fusion_audit22.py sources
python -B test_fusion22.py
python -B fusion_audit22.py controls
python -B fusion_audit22.py assistance
```

The first control restoration checks the two AIGIS-only score profiles. The second checks all three externally assisted profiles. Both rebuild the full design matrices and compare numerical digests. They recheck 240 calibration assignments for each profile. The retained `corrections.npz` carries residual predictions only. Its receipt also contains the digest of every fitted model.

To retrain instead of restoring the five packets, replace the last two commands above with

```sh
python -B fuse_train22.py replica self
python -B fuse_train22.py dual support rotated
```

This trains 10,800 small residual estimators. A particular pair uses 27 estimators, corresponding to three partition choices × three booster seed groups × three calibration samples. The trainer validates every saved model by reloading it and reproducing its margins. On interruption, rerun the same command with the same sources and material. Earlier cells are checked before proceeding. There are no new Komet fits at this step.

## Analysing a sealed study

The decision stage puts each of the 32 final scores through the same validation policy and preserves the 90 cell sensitivity controls. It also issues all whole-block validation coverage thresholds, midrank distance cuts and exact opportunity weights. Inputs to one pair’s forecast can include only the designated historical records and the fitted estimates for that pair. Applying a fixed budget to the whole development panel is a separate comparative readout.

```sh
seal() {
    python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"
}
parent=$(seal "$F5_KM/locked/lock.json")
python -B fuse_issue22.py --matched "$parent"
python -B fusion_audit22.py scores
pin=$(seal "$F5_KM/experts/locked/lock.json")
export F5_REVIEW="$PRIVATE/reviewed-F5"
python -B fuse_read22.py public --seal "$pin"
python -B fuse_read22.py intervals --seal "$pin"
unset F5_REVIEW
python -B fusion_audit22.py tables
```

The numerical equality checks assume the original fitted score arrays and software. Fresh base fits can have different signatures. In that case, retain the independent local manifest, check the design and run the readout with its new seals. Do not substitute unrelated or reserved outcome folders. The study uses a previously reviewed retrospective panel.

## Interpreting the files

- `public/summary.tsv` separates model families and all fixed opportunities. `paired.tsv` carries nominal paired intervals. Its receptor and molecule macro scores consider only groups with both types of record.
- `public/positive_coverage.tsv` changes the threshold for making a positive call. `selective_coverage.tsv` instead keeps the MCC rule and withholds decisions closest to its validation cutoff. Conditional error is among retained decisions of either sign. Recall keeps all 2,578 original reports in its denominator.
- `public/cells.tsv` exposes sensitivity across the nine per-profile cells. `intervals/crossed.tsv` contains 4,096 paired product resamples. All validation and assessment examples sharing each molecular connectivity group or receptor get the same corresponding multiplicity. The effect on the number of reports is expressed per 5,340 pairs.
- `method_class` separates the original Komet, matched Komet, Komet with the transferred AIGIS correction, AIGIS-only estimates and the Komet-assisted experiments. Compare the AIGIS-only estimates with historical Komet when assessing a possible change to the original competitive result.

The original inference configuration, public launcher and production recovery point are outside this study. No operating point from it is installed by the procedure.
