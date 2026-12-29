# What does a drug–protein graph transfer to two held clusters?

[Findings and comparisons](../../evidence/km_graph/README.md) · [Controlled rewiring](TRANSFER.md) · [Fixed occupancy](CYCLE.md) · [Within-rectangle diagnostic](FIXED.md) · [Score projection](PROJECTION.md) · [Additive controls](ADDITIVE.md) · [Training permutations](REPETITIONS.md) · [Source and score digests](proof.json)

This study uses two previously inspected, explicitly designated development panels. There are 14,928 BindingDB examples and 9,766 BioSNAP examples. Only BioSNAP uses a sampled nonreport as the negative class here. No record in these packets is an independent reserved evaluation. The regular AIGIS launchers do not consume these experimental arms.

## Read-only verification

Run from `research/phase22/studies/km_graph` with Python 3.11, a checkout retaining LF endings, and the adjacent `../komet` study. The command uses only the standard library. It verifies the current scripts against the source digests, the seven shared graph routines, the public evidence manifest, every public file digest, and every data row count. Each public table matches the signed aggregate exactly except `movement.tsv`. The latter groups the repeated appearance counts by stage, outcome, endpoint type and degree stratum. The full source digests and recomputed compact digests are included.

```sh
python -B replay_graph22.py public
```

Under the prior protected study root, the following extra check verifies the original score arrays and aggregate files. It hashes the files without opening any label table. Set `XXII` to the protected campaign root, or pass `--root` with the directory containing `measureA`, `cycleMeasureA`, `marginA`, `projectB`, `focusA`, `addReadA` and `reviewRepeatA`.

```sh
python -B replay_graph22.py private --root "$XXII/results/km_graph"
```

## Reproducing on the authorised cluster

Use a scheduled Linux CPU worker with the original private environment, including Python 3.11, NumPy 1.26.4, SciPy, LightGBM 4.6.0, scikit-learn and threadpoolctl. All seven shared source files come from the F5 mechanism packet, but this application receives its own double-cold matrices. No F5 rows or prediction vectors enter the evaluation.

The checked-in compatibility copy of `crossed/reference19.py` requires an explicit `XIX` binding. Historical job receipts bind the original dependency byte for byte. The helper below reconstructs all eight files in a fresh scratch directory, taking that one original module from [Phase XX](../../../phase20/crossed/reference19.py). It validates every hash before printing the directory. Use a Git archive or an LF checkout. Set `XIX` and `XVIII` to the corresponding protected campaign roots. Do not place fitted assets, panel archives, probe outputs or per-query predictions in the repository.

| Binding | Required protected resource |
|---|---|
| `CZ` | `inputs/bindingdb.npz` and `inputs/biosnap.npz`, verified by `crossed/manifest.json` |
| `XX` | `crossed/axes_a` and the two archived Phase XX report directories under `crossed`, pinned by `crossed/report22.py` |
| `XX_SCR` | Original regenerable crossed axes under `crossed`, matching the protected axes receipts |
| `XXII` | Protected result root. Training, review and conditional-margin outputs live under `results/km_graph`. |
| `SCR` | Private scratch root needed during import of earlier modules |
| `CROSSED_CODE` | Verified temporary directory from `prepare_crossed22.py` |
| `GRAPH_CODE` | `$PWD/../komet` |

Use one BLAS thread per process. The original runs used 20 CPU cores and 15 GiB requested RAM per cohort during fitting, and 10 GiB during review. Run each line for both cohort names, one at a time per allocation. Model states are written once per held rectangle and checked before reuse. Leave all independent-evaluation bindings absent.

```sh
set -eu
CROSSED_CODE="$(python -B prepare_crossed22.py)" || exit 1
export CROSSED_CODE GRAPH_CODE="$PWD/../komet"
export THREADS=20 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW
python -B test_bridge22.py
python -B test_cycle22.py
python -B fixed_test22.py --test
python -B project22.py --test
```

The primary supported path reuses the original private fit receipts. The review checks each of the two archive seals before evaluating a cohort. It can write a separate output directory using distinct alphanumeric names. Reusing `measureA` or `cycleMeasureA` is unnecessary. Compare the fresh summary TSV digests to `proof.json`.

```sh
python -B bridge_review22.py bindingdb bridgeA rereadBridge \
    --seal 2aaed3f5ce68e9a15983f4f42ba655a9d2a00d6ef43650103457932bda2c9b8a
python -B bridge_review22.py biosnap bridgeA rereadBridge \
    --seal 0b679a1812a2631519664fbc110a7e621933253a879fc6bdfc40002ce0962018
python -B cycle_review22.py bindingdb rereadCycles \
    --seal 562cb078bc4e43388e413703ed32a0a6da87b6e0351b106354045ae5da840871
python -B cycle_review22.py biosnap rereadCycles \
    --seal a2f101e675a61c589a18f2d7ff79c80283fc164146e34fad162afaab1c5242b4
python -B fixed_test22.py --output rereadMargins \
    --bridge 2fe9740ab558bbbbf7a4f8ac2887d2742272769f05c8bda19ba5ec1e1eba3d6c ea930f39989f857dd8062f2355fbbaa320be68f08b84aa525f88c3744914f23c \
    --cycle fe14ca1226dbf27a3b0be9697139ab45ea67bae6d9038282bff7d1cc2837f35f 4057ff58bc33768bef33d6814a4075390715676ac71146b57adbe857c4e65f78
```

The final command reads only the original `measureA` and `cycleMeasureA` forecasts after checking their receipt, names, folds, vector digests and identical aligned forecasts. The comparison examines the allocation of labels on the already scored development rectangles. The output parameter changes only its destination. A small two-core worker is sufficient for this step.

With 20 workers, `python -B project22.py --output rereadProjection` takes the same `--bridge` and `--cycle` arguments as the last command. It seals the scores for all 96 eligible cells in each cohort before loading outcomes. Standardise the duplicated ligand–protein records as described in [the projection design](PROJECTION.md).

## Training and provenance

The earlier graph study can be retrained using `python -B bridge_train22.py COHORT bridgeA` and the fixed-table extension using `python -B cycle_train22.py COHORT`. For the extension, restore the **original** `bridgeA` archive first. The program checks its fixed prior seal and exact matrix digests. A new study can use a separate `XXII` output root. Never overwrite a verified run. A fresh training receipt includes timing and scheduler lineage, so its digest can differ even when the underlying forecasts agree. A new reader should use its new seal and a separate destination. The archived cycle script deliberately rejects a mismatched predecessor.

Each cohort has six partitions and 16 outer rectangles per partition. The disjointness test excludes both endpoint identities and their clusters. In each of the 96 outer reference banks, generate out-of-fold calibration inputs from nine still stricter inner reference banks. The graph at any given step uses labels from its own legal training bank. The outer score is learned from the eligible calibration outcomes. The scoring step waits for all model and forecast receipts before comparing held outcomes. Every source arm is a development analysis on this protocol. Feature pretraining, panel composition, repeated allocation and prior method selection remain potential sources of bias.

## Additive and repeated controls

Restore the protected `marginA`, `additiveA`, `cycleA` and `repeatA` signatures and their original input folders before using these readers. Point `XX_SCR` at the same regenerable scratch tree used during fitting. If the 123-column scratch vectors have expired, regenerate them from the source and cycle seals below. This step checks weight digests, the complete set of roles and the previous sketch vectors. Scratch replay presumes the same numerical environment. The reader verifies all eligible assignments before comparing the signed outcomes.

```sh
B_MARGIN=0cb474f79545d39f1f53f860b54ae595ee087f9a2ddfad648df2bbd3ba4fb489
S_MARGIN=2733f9903aeecd01eb452e8e1c69825cea4548ad868f3d9d73974e8e5e58dc7a
B_ADD=fb0e2116bbc32e7b4094a122cc6a75f00f0fa38cb376d3e4bfda41caeeeba93c
S_ADD=43331e830eb4b26a441015c56a2d968d3281a1b1408bdbc1d5b3c6323c94d177
B_REP=d39f9b58640d6b0bc173d8f771cfd3c735f9a98314246ca7610b60d1a100531c
S_REP=c8028fd8373ec05608f49c4184b2e05af69ae97956b429212abd3f5ce1bfed40
python -B additive_read22.py bindingdb additiveA rereadAdd --seal "$B_ADD"
python -B additive_read22.py biosnap additiveA rereadAdd --seal "$S_ADD"
python -B focus22.py --control "$B_MARGIN" "$S_MARGIN" \
    --fit "$B_ADD" "$S_ADD" --output rereadConcentration
python -B repeat_read22.py --repeat "$B_REP" "$S_REP" \
    --control "$B_MARGIN" "$S_MARGIN" --output rereadRepeat
```

For the [historical additive controls](ADDITIVE.md) use `python -B additive22.py COHORT` in a separate training root. This estimates all effects on legal historical examples. For the [repetition diagnostic](REPETITIONS.md) restore the archived additive and sign control packets and run both commands below. Use a fresh destination for new work. Only scratch restoration with the matching unmodified source may reuse the original directory. Supply the resulting signatures and corresponding `--series` to a subsequent reader.

```sh
python -B repeat22.py bindingdb --source "$B_ADD" --output repeatB \
    --cycle 562cb078bc4e43388e413703ed32a0a6da87b6e0351b106354045ae5da840871
python -B repeat22.py biosnap --source "$S_ADD" --output repeatB \
    --cycle a2f101e675a61c589a18f2d7ff79c80283fc164146e34fad162afaab1c5242b4
```

The reader's `pack_cluster` calculation draws 128 seeded random orderings of distinct cycles. For each order it takes a cycle only when none of its chemical or receptor groups has appeared in the accepted set. Each selected cycle gets equal weight in that ordering. Average those weights over all orderings, then apply the same weighting vector to every candidate. `pack_id` and `pack_edge` use the corresponding identity or record constraint. The subsets are maximal under their ordering. There is no guarantee they are the largest possible. The purpose is to remove overlapping motifs from each comparison while measuring the sensitivity to that removal.

`repetitions/*/means.tsv` uses the ordinary unweighted average of cell metrics over eligible rectangles. The `sensitivity.tsv`, `draws.tsv`, `exchanges.tsv` and `banks.tsv` files contain separately the motif weighting comparisons, per-draw score summaries, sign-change counts by draw and per-bank mobility diagnostics. An omitted training feature cannot be assessed from the held contrasts alone.
