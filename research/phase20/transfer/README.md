# Protein evidence on the supported 2025 time split

Every receptor competes from the first step. Each learner scores 1,593 historically supported human proteins for the same molecules. The 20,876 eligible fitting queries precede the 2025 window. When constructing the recent historical update for a fitting molecule, omit its chemical and study fold. Freeze forecasts before reading the later outcomes. The 2025 period was already used for development.

Of 21,470 later queries, the stand-alone comparison excludes 75 alerts, leaving 21,395 molecules and 17,810 positive queries in 258 groups. A separate integration check keeps the earlier decision for protected cases and uses 17,884 positive queries. MAP@10 excludes queries with no measured active. Active and weak counts include all returned lists in the relevant population.

## What changed with the fit

| Training | Seeds | Chemistry | Reassigned protein | Aligned protein | Aligned minus reassigned, 95% interval |
|---|---:|---:|---:|---:|---:|
| [Direct dense fit](DENSE.md) | 3 | .613655 | .639567 | .585896 | −.053670 [−.104152, −.010641] |
| [Frozen ligand encoder](ANCHORED.md) | 3 | .644269 | .641473 | .661420 | +.019947 [.003955, .037892] |
| [Fresh initialisations](OPPOSED.md) | 5 | .645855 | .644600 | .652787 | +.008187 [−.001899, .019353] |
| [Measured weak penalty](OPPOSED.md) | 5 | .635957 | .632909 | .644918 | +.012010 [.002531, .023892] |

The chemistry arm learns from measured responses for each receptor without propagating scores between receptors. The reassignment keeps support strata while moving identities. The anchored graph beat chemistry by .017152 [.002184, .034434]. With fresh initialisations this fell to .006932 [−.006189, .021982]. The extra penalty gave .008962 [−.000831, .021117]. All intervals use 4,096 paired resamples of the grouped development data. They condition on the trained fits and the selected protocol.

In the first study, language-model embeddings pooled around selected protein regions beat control regions by .042535. This reversed to −.007748 with the stabilised training. In the protected integration check the best last-place substitution reached .691946 against .691868. Neither five-seed family beat the stronger reference. Retain the correspondence control and the anchored fit for study. Keep the incumbent retrieval rule.

## Evidence and reproduction

The [index](evidence/index.json) pins 24 source and protocol files, four private report manifests and the public summaries. The original CSV writer emitted CRLF for TSV files. The public files use LF. Both digests are recorded. Fit receipts carry digests of private model and forecast files. There are 192 arm and seed records, including matched reproducibility controls. The comparisons reuse outcomes and some baseline fits.

The development record includes every arm and ensemble in each study. In each directory, **summary.tsv** contains performance, **effects.tsv** contains contrasts, **training.tsv** contains training receipts and **protocol.json** fixes the design.

- [Direct](evidence/dense_a/summary.tsv) and [contrasts](evidence/dense_a/effects.tsv)
- [Anchored](evidence/anchored_a/summary.tsv) and [contrasts](evidence/anchored_a/effects.tsv)
- [Repeat](evidence/repeat_a/summary.tsv) and [contrasts](evidence/repeat_a/effects.tsv)
- [Penalty](evidence/opposed_a/summary.tsv) and [contrasts](evidence/opposed_a/effects.tsv)

Run `python research/phase20/transfer/test_calendar.py` from the repository root to check the sources, arm and seed coverage, denominators and 928 paired changes without accessing individual records.

A private refit requires the historical materials in [scales20.py](scales20.py), [cxcontract19.py](cxcontract19.py) and [issue_field20.py](issue_field20.py), plus Python with PyTorch, NumPy, SciPy and threadpoolctl. Use the authorised Linux batch environment with RUN, XX, XIX, XVIII, BIO, SCR and THREADS, a clean results location, LF sources, enabled assertions, and one CUDA device with bfloat16 support per training worker. Preserve pinned inputs and the archived analysis. Use a separate output area and an independent process per stage.

1. Prepare the history blocks and fixed receptor graphs with `dense_source20.py`. All invocation names below are relative to this directory and run under Python.
2. Direct fit uses `dense_fit20.py I` for each I from 1 to 4. Await all four, then run `dense_issue20.py` before `dense_review20.py`.
3. Anchored fit uses `anchored20.py I` for each I from 1 to 3. Await the fits, then run `bound_read20.py seal` and `bound_read20.py review` in that order. This uses the corrected assessment reader.
4. For each of `repeat` and `opposed` as MODE run `response_cost20.py MODE I` for I from 1 to 5. Await that family, then run `cost_read20.py MODE seal` and `cost_read20.py MODE review` in order.

The worker verifies source and historical digests. Private arrays and fitted parameters are required to recompute predictions. The public [research interface](../README.md) uses separate installations.
