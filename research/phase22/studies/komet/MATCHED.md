# Matching reference sets with Komet

This supplement extends the [workload analysis](README.md) using the previously reviewed F5 BioSNAP held-protein panel. The private files are required to reproduce the scores. This folder contains research methods, aggregate checks and numerical digests only.

## Design

[MATCH.md](MATCH.md) fixes the Komet hyperparameters and names the comparator. [PARTITION.md](PARTITION.md) fixes the equal-count single-objective controls. [TRANSFER.md](TRANSFER.md) gives the subsequent receptor assignment study. Keep the following comparisons distinct.

* The historical Komet score averages three starts trained on all 19,375 eligible pairs. It uses the originally selected regularisation of 10⁻⁵. The 2,768 validation pairs include 2,767 pairs whose receptors occur in that full training set. All 436 assessment proteins are absent. The fresh full-data reconstruction checks numerical drift.
* A and B partition the training receptors separately. For each receiving protein and partition, omit its entire outer group. Include five further fits that omit the same outer group and also a group of the other partition. The 25 crossed reference sets serve both directions. Each received score therefore sees six eligible sets. The 10 outer and 25 crossed references require 105 Komet fits over the three original starts. The three fresh full-data fits bring the total to 108.
* Both the matched Komet mean and each single AIGIS branch use 18 base learners. The outer control uses three. For the full and half corrections of each branch, reuse the same held-protein calibration assignments, 2,560 training records per correction and 27 corrections per receiving pair. The half controls change the multiplier only. Two-objective AIGIS instead combines 36 base learners before the 27 corrections. Matching row indices and counts leaves the algorithms, feature spaces and compute budgets different.
* Matched Komet plus the correction is an experimental transfer of AIGIS calibration to Komet. Komet scores keep their original units. For each branch, the conservative offset is mean margin minus its population standard deviation. The 29 calibration features duplicate the single branch in the two branch slots to keep the exact computation and width. A duplicated slot adds no fitted learner. Three calibration partitions, five outer groups, eight independent correction groups, nine fits and two directions give 2,160 fits per single branch. Every historical held-out assignment is checked again.
* The molecular landmarks and centring population are determined from each bank's training molecules. The Komet protein decomposition uses all 2,181 descriptor identities as in the historical run. This is a transductive use of unlabelled features. The six-set protocol excludes the receiving receptor from each fitted label pool. The classification threshold is the highest cutoff maximising MCC on the complete 2,768-pair validation split, retaining whole tied score blocks.

## Replay the archived fits

Complete [the upstream calibration replay](../support/RESAMPLING.md) through `guard_bindings.py compare`, preserving the private bindings described in the [workload replay](README.md). Keep `F5_KM` under a fresh protected output path outside the repository and the earlier directories. It can be the path used for the workload replay because these writers use separate output subdirectories. `F5_KM_ARCHIVE` points to the protected matched score archive with the files listed in `matched_archive.json`. The correction replay requires three small files per fitted branch, the two reference score packets and a CPU probe packet. It does not need every saved booster. The training packet needs the authorised archived `komet.py`, bound as `F5_KOMET_SOURCE`. Pin the file from the original checkout to the exact source digest in `km_sources22.py` and [MATCH.md](MATCH.md). Do not place private materials in the repository.

Use the environment and single-thread numerical settings of the workload replay for CPU scoring. These commands assume a private root named `PRIVATE`.

```sh
export F5_KM_ARCHIVE="$PRIVATE/matched-score-archive"
export F5_KOMET_SOURCE="$PRIVATE/komet/komet.py"
export CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW F5_NEW_FITS
python -B matched_audit22.py sources
python -B prepare_km22.py
python -B match_rows22.py
python -B test_transfer22.py
python -B test_transfer_audit22.py
python -B matched_audit22.py aigis
python -B proof_match22.py
python -B matched_audit22.py komet
python -B portability_comparison22.py matched --save
python -B match_rows22.py --completed
python -B locks_km22.py
python -B matched_audit22.py scores
```

The first replay builds a private, hashed input packet with training outcomes only. The assignment test verifies 60 directed reference sets against the existing [volume audit](../../evidence/f5_receptor/support/guardRepeatA/volume.tsv). The synthetic checks verify one assignment per protein, boundary ties and paired effects. The single-branch test checks 989,388 score positions in both directions and 20 comparisons at equal learner count. The restored calibration receipts record both the original digest and the new provenance. Model parameters and score arrays remain unchanged.

## Release outcomes only after sealing the scores

Keep `F5_REVIEW` unset until both lock steps finish. The transfer controls add no training. They compare higher against lower protein support under fixed profiles. Only the original F5 development review directory may be used. Never substitute independent outcomes.

```sh
seal() {
    python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"
}
matched=$(seal "$F5_KM/locked/lock.json")
python -B lock_transfer22.py --parent "$matched"
transfer=$(seal "$F5_KM/transfer/locked/lock.json")
python -B matched_audit22.py transfer
export F5_REVIEW="$PRIVATE/reviewed-F5"
python -B review_km22.py public --seal "$matched"
python -B review_km22.py intervals --seal "$matched"
python -B review_km22.py sensitivity --seal "$matched"
python -B bank_impact22.py --matched --seal "$matched"
python -B review_transfer22.py --seal "$transfer"
unset F5_REVIEW
python -B matched_audit22.py tables
```

The published table checks require the archived forecast digests and exact numerical environment. Fresh fits can differ across processors or software versions. Keep them in separate output directories with their own decision seals and drift tables.

## Refit on a scheduler allocation

Use a fresh `F5_KM` and repeat the preparation through `prepare_km22.py`. Bind `F5_KM_FITS` to a separate persistent directory outside `F5_KM`, `F5_FAMILY` and the checkout. Require at least 4 GiB for the 108 protected states, margins, receipts and associated metadata. Keep the training job isolated from the outcome directory. Only the two prepared `materialsA` trees and the source files are necessary during the fits.

The matched refit used Python with PyTorch 2.9.1+cu128 in CPU mode and NumPy 2.4.6. The reference run assigned 40 CPU cores on one host to two workers. Choose `--workers 1` in a smaller allocation with 20 cores. The independent probe can be scheduled separately on 20 CPU cores. The script checks core allocation against `THREADS` or `NCPUS`. Preserve the number and identity of the workers on continuation.

```sh
export F5_KM_FITS="$PRIVATE/km-fitted-states"
export CUDA_VISIBLE_DEVICES=-1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=20 MKL_NUM_THREADS=20
unset F5_REVIEW
python -B train_komet22.py verify
python -B test_cpu_match22.py
THREADS=20 python -B cpu_probe22.py
THREADS=40 python -B cpu_match22.py \
  --material "$F5_KM/materialsA" --prior "$F5_FAMILY/materialsA" \
  --destination "$F5_KM_FITS" --threads 20 --workers 2
python -B train_komet22.py export
```

Each fit commits its margin and parameter digests only after a readback reproduces every issued margin. A retry resumes from those receipts. The export copies the two sealed forecast packets into `F5_KM` and leaves the full states under `F5_KM_FITS`. The independent CPU probe records the first full-bank start from a separate process. It does not supply scores to the matched estimators.

A separate CUDA sensitivity can use `train_komet22.py pilot` in an isolated GPU allocation with the scheduler's device and fresh directory bindings. The three predictions cover full, outer B0 and joint omission A0B0 at seed 7931. Place this export as `pilotGPU` under the CPU scoring tree to run `portability_comparison22.py whole --save`. The optional `train_komet22.py complete` command continues from that GPU pilot to 108 GPU fits. It describes an alternative experiment. The reported matched study uses the two CPU workers. Never pool hardware variants as extra starts.

Return to the single-thread numerical environment of the workload analysis. Check all three pilot roles and 108 full receipts, then reconstruct the fits of the three single-objective calibrators.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW
python -B margins_km22.py --pilot
python -B margins_km22.py
python -B portability_comparison22.py matched --save
python -B match_rows22.py --completed
python -B controls_km22.py specific ranking komet
python -B proof_match22.py
python -B locks_km22.py
```

Continue with the two seal commands and review instructions above. Omit the `matched_audit22.py` score, transfer and table equality checks for fresh fits. They intentionally enforce the original packet bytes. Preserve the new output manifests. Compare drift, within-model start variability, validation thresholds and fixed-call operating points. A correlation over raw margins alone cannot establish decision equivalence.

## Boundaries

A matching result means the same training rows under the same number of forecasts, with method-specific features, fitting algorithms and hardware. The matched Komet corrections reuse AIGIS's validation-free training assignments. The direct Komet forecasts remain the essential control. The model-selection rule does use validation labels to establish a separate call threshold for each method. The 5,340 development records were already examined in earlier phases. The receptor and molecule resampling intervals are nominal and do not account for model selection or multiple comparisons. Predicting a sampled non-report is an error against this retrieval benchmark. It does not establish biochemical inactivity.
