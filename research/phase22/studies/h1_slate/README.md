# Reproduce the H1 pharmacological history study

This is a research-only replay against one frozen archive. It does not accept arbitrary compounds. The official predictor, training data and competitor software are untouched. For the interpretation and 55 direct comparisons, see [the supporting tables](../../evidence/h1_slate/README.md).

## What the commands do

1. `transfer_h1.py` can reconstruct the two corrected candidate lists and nine historical policy outputs from the seven protected inputs below, with neither a benchmark target-label file nor a comparator forecast. It verifies eleven independent order hashes. By default it writes only the historical estimates. With `--screen` it also constructs eight source-pruned variants. Each order is an int16 array of 107,869 rows by ten distinct targets. Positions use the historical 2,637-column storage axis, restricted to its 2,117 common targets. The reader uses the saved query coordinates. The term `public` in earlier archives means visible to the model before outcome review. Do not release their contents.
2. `exposure_h1.py` independently reconstructs a mask over the older training records and a separate family of evaluation filters. It reads only identity fields of the public challenge, including molecule and article identities stored in files that also contain labelled columns. The ranking program receives only the earlier-training mask, with an exact digest check. It never receives the recipient filters, labels, assay IDs, competitor ranks or mixed-panel membership.
3. `assess_h1.py` verifies all 19 arrays and then opens the historical development outcomes. The reader aligns each original comparison to the signed Phase XX table before applying the recipient masks. It does not request a network connection or touch reserved evaluations. Full tables can include additional sensitivity rows beyond the compact publication.

## Required protected files

Use authorized copies and the private phase layout. Set `XIX`, `XX`, `XXII` to their corresponding runtime roots. The sibling [H1 methods](../h1/README.md) are code dependencies. Set `STUDY_H1` only if they have been relocated. Run with line endings preserved, Python without `-O`, one BLAS thread and a UTF-8 locale. The tested stack is Python 3.11.9, NumPy 1.26.4, SciPy 1.17.1 and pandas 2.2.2. See `manifest.json` for hashes.

* Under `XIX/modern/response01/` use `training.json`, `training.npz` and `relations.npz`.
* Under `XX/competition/response_a/` use `public.npz`.
* Under `XXII/results/h1/response/` use `compact.json`, `primary.npz` and `disagreement.npz`. These are 1,881,132 historical candidate opinions in the signed enumeration. The [H1 replay](../h1/README.md) describes their construction.

The first optional step below also requires the registered exposure receipts, the Phase XIII identity, common-axis and historical bank files, and the local ChEMBL 34 PostgreSQL archive in the original sibling layout. `exposure_h1.py` pins the database, streams selected columns without a temporary database and verifies the earlier release-36 identity extract. Set `PG_RESTORE` to a trusted compatible utility on another platform. The archived executable is checked at the original location. The audit does not download files. When an authenticated archived masks directory is already available, the first step may be skipped.

The last step requires the [archived development assay inputs](../h1/README.md) and `research/phase20/competition/evidence/archived_direct.tsv`. The latter can be provided as `ARCHIVED_DIRECT`. The historical reader checks the earlier Phase XV lock and twenty-eight input digests against the Phase XIX verification record. All outputs must be new private directories outside the checkout.

## Commands

From this directory in a shell with the roots configured and `RUN` pointing to private working storage, run the following in order.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B exposure_h1.py --out "$RUN/masks"
python -B transfer_h1.py --screen "$RUN/masks" --out "$RUN/orders"
python -B assess_h1.py --screen "$RUN/masks" --run "$RUN/orders" --out "$RUN/grades"
```

To perform only the original outcome-free forecast, use `python -B transfer_h1.py --out "$RUN/original"`. With no screen, this cannot be passed to the full exposure assessment.

The issued report records the ordering hashes and the source code used. Binary array digests cover C-contiguous, little-endian int16 storage. The assessment checks the signed array hashes even if a different compressor changes the file bytes. All policy comparisons use the same lists across endpoint types. The full historical result is descriptive because some source records overlap training. Use `screened` plus `pruned_report_slack` for the source sensitivity. The restricted history masks never remove exposures from the pre-existing response weights. The recipient restriction addresses detected overlaps on a common basis.

## Checks

`python -B check_h1.py` tests panel counting, document weighting, disputed-candidate decisions, rare-target fallback, hash rejection and evaluation arithmetic using small synthetic examples. `python -B check_h1.py --grades "$RUN/grades"` also checks supported release figures and the canonical TSV hashes. The checks do not recreate or publish individual outcomes. Keep `filters.npz`, `orders.npz`, the historic identifier maps and all measured inputs in protected storage.
