# Protein feature transfer at fixed endpoint counts

[Design](SUBSPACE.md) · [Matched views](MATCHED_VIEWS.md) · [Evidence](../../../evidence/km_graph/exact/README.md) · [Code and forecast receipts](evidence.json)

This research supplement shares the same development inputs as [the parent graph study](../README.md). The public files contain only source and aggregate comparisons. No production model consumes this experiment. None of the commands points at the reserved challenge.

## Verify the public data

Start in `research/phase22/studies/km_graph`. Use an LF checkout and Python 3.11. The verifier uses the standard library and checks the numerical controls in addition to hashes.

```sh
python -B replay_graph22.py public
python -B exact/check_exact22.py public
```

With access to the original protected output root `XXII`, `python -B exact/check_exact22.py private` additionally hashes all saved review tables, operator archives and the role-by-role training receipts, without reading any held labels. Calculations that touch these files should use a scheduled Linux worker.

## Restore and run

First follow [the earlier setup](../README.md), including its environment, signed crossed dependencies, protected data and earlier model packets. Also restore the prior graph and sign-control score matrices in `measureA` and `cycleMeasureA`, the additive, cycle, repetition and exact fit folders, the original `exactReadC` scores and summaries, and the `marginA` receipts. These jobs use the same two panels exclusively. The commands below assume the current directory is the parent graph study.

```sh
set -eu
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export THREADS=20 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW
python -B exact/subspace22.py bindingdb --test
python -B exact/matched_views22.py bindingdb --test
```

The first synthetic test checks the spanning-forest basis against an explicit feature fit, reverses edge order, adds arbitrary endpoint shifts and checks singleton queries. Both synthetic tests exercise model and query serialization with the actual compatibility writer. All scientific reads require complete per-cell archives. The protected forecasts retain the original element order.

The following commands restore or check the original study. The mobile subspace fit uses 18 processes on a 20-core, 18 GiB worker. Each matched-channel study uses 20 workers with a 14 GiB allocation. Use a separate scheduled job for each cohort and stage. Keep previous outputs in independent read-only backups. Use an empty copy of the binding root when performing a new full refit. Repeating a fit on an existing archive must leave the matching receipt unchanged.

```sh
B_PRE=d39f9b58640d6b0bc173d8f771cfd3c735f9a98314246ca7610b60d1a100531c
S_PRE=c8028fd8373ec05608f49c4184b2e05af69ae97956b429212abd3f5ce1bfed40
B_EX=2c4a35e451413d0eaab42b1839ce09df55b9660ecf4e90103c973ad606682ea3
S_EX=7c4b2c09a1141beb026071cd3ab77410bf9b44686f0424d1c0fdcdf45953e460
B_CTL=0cb474f79545d39f1f53f860b54ae595ee087f9a2ddfad648df2bbd3ba4fb489
S_CTL=2733f9903aeecd01eb452e8e1c69825cea4548ad868f3d9d73974e8e5e58dc7a

python -B exact/subspace22.py bindingdb --series exactB --source "$B_PRE" --workers 18
python -B exact/subspace22.py biosnap --series exactB --source "$S_PRE" --workers 18
python -B exact/subspace_read22.py bindingdb --series exactB --fit "$B_EX" \
    --context "$B_CTL" --output rereadExact
python -B exact/subspace_read22.py biosnap --series exactB --fit "$S_EX" \
    --context "$S_CTL" --output rereadExact
```

The matched-view control expects the original protected `exactB` and `exactReadC` files. It authenticates its forecasts first and independently checks the training histograms and all receptor maps. The indicated examples use a distinct target folder for the matched readout.

```sh
B_VIEW=cf5238783e91cfa079006ee85b267bcf50a0bfcfee34334d5190764da0a1ac0f
S_VIEW=405d8297f03356b3887afd21ee377e5c6cef16126fde227a9dea68ba9a41854b
python -B exact/matched_views22.py bindingdb --series viewsA --source "$B_EX"
python -B exact/matched_views22.py biosnap --series viewsA --source "$S_EX"
python -B exact/matched_read22.py bindingdb --series viewsA --source "$B_VIEW" \
    --prior "$B_EX" --context "$B_CTL" --output rereadViews
python -B exact/matched_read22.py biosnap --series viewsA --source "$S_VIEW" \
    --prior "$S_EX" --context "$S_CTL" --output rereadViews
```

Each script saves a model-design seal and issued records separately. The scores for the 96 rectangles per panel remain under `XX_SCR/km_graph` as regenerable arrays. If missing, reconstruct them with the corresponding training program. Retain the signed per-role state under the `XXII` root. Match the original library versions and hardware before expecting identical digests. The role records retain the principal weights. Pinned source, landmarks and deterministic assignment seeds allow reconstruction of the other controls. The matched-view study checks all 4,608 map sets across the two panels.

## Reading the columns

- `main` is the exact finite-product model on all individually movable training rows. `extended` keeps the unconstrained undirected cycle space on single addresses, so some fixed signs can now influence the fit.
- `reassigned` and `crossed` shuffle training protein and compound identities, respectively. `vertex` averages the 24 forecasts trained with feasible alternative signs. `maximum` uses the largest attainable number of simultaneous changes. `historical_exact` is the earlier random sketch after exact removal of additive effects.
- `full` corresponds to `main` and `catalogue` to `annotation` in the second study. The score vectors agree after a tolerance check on recomputation. `strict` and `binned` predictions average 12 refits. `delta` is the aligned score minus this average. `add_full_strict` and analogous controls use one quarter of that difference with the incumbent. `boost` uses its full strength.
- `comparisons.tsv` contains within-rectangle paired effects. `whole_contrasts.tsv` gives separately the average-score, whole-panel sensitivity. Each comparison column ending in `_positive` counts allocations whose change was strictly positive. Allocation counts do not represent independent replicates.
- `placement.tsv` considers only the distinct held motifs at the indicated length and weighting. An anchor difference is a simple change in concordance. In the first experiment `ge_observed` compares each row's concordance with the 24 feasible-control concordances of the main kernel. It is descriptive.

## Integrity notes

The initial implementation reached the numerical checks and then failed to save a role because an output field used the writer's filename argument. No result from that attempt enters these tables. The fixed implementation round-trips model and query fields in the synthetic test. A first read of the corrected models halted because its training-label digest used the archive's native integer width. The revised audit checks numerical equality before hashing the same int32 representation as the fit. Comparison of both issuance records across all 192 roles showed identical score digests, labels of prediction columns, and source-model identifiers. Only the reader code digest changed. No refits followed that correction.
