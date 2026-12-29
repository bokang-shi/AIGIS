# Calendar-frozen retrieval and opposing measurements

These results concern two open development rosters and two training clocks. Both use the original 2,117 eligible receptors. Run `python verify.py` from this directory to check the source closure, issued-order fingerprints, table counts, paired changes and resampling estimates against the adjacent evidence archive.

The earlier roster has 32,666 first reports in 2023, including 25,379 molecules with an observed active and 2,664 with both an active and a weak outcome. The later roster has 18,323 eligible original queries, 14,631 positives and 6,119 mixed cases. Its internal key 2024 identifies a pre-existing evaluation roster. It makes no assertion about the exact year of each measurement. Query 15,874 remains excluded. No reserved outcomes or production changes enter this study.

## Results

The table reports MAP@10 on all positive molecules and paired 95% bootstrap intervals for the Joint change. Counts are the net changes among all queries at ten. An increase in weak targets is a cost. The earlier resampling unit is a chemical framework. The later unit is the original chemical group.

| Roster | History | Independent | Joint | Change [95%] | Active | Weak |
|---|---|---:|---:|---:|---:|---:|
| 2023 | Dated | .569820 | .577852 | +.008032 [.005897, .010103] | +242 | +148 |
| 2023 | Guard | .549390 | .557137 | +.007748 [.005845, .009706] | +260 | +220 |
| Later | Dated | .563565 | .578898 | +.015333 [.010972, .020143] | +270 | +99 |
| Later | Guard | .532688 | .546017 | +.013330 [.009473, .017551] | +270 | +180 |

In 2023 the corresponding first-document clustered intervals are [.003608, .012457] and [.003343, .012153]. Removing the ten ambiguous raw dates gives .569864 and .577898 under Dated. Gains depend on the query weighting. Averaging changes equally across first documents gives −.004900 under Dated and −.004486 under Guard. The largest studies contribute heavily.

Dated holds the entire 2023 query roster out of training and donor retrieval, resolves conflicts within each historical clock, and uses observations through 2022 for both evaluations. Guard adds a combined exclusion of 13,646 known framework keys derived from the original and 2023 rosters, with both raw and canonical earlier identities represented. Unknown frameworks remain flagged. The prior Surface models use retrospectively reconciled events through 2022 for first reports and through 2023 for the later roster. Their outcome tables and historical receipts remain separately identified.

Independent applies .45 times direct activity probability plus .55 times the product of reporting and conditional sign probabilities. Joint uses 24 other molecular owners, receiver evidence and a discount on globally frequent receptors. The seven synthetic earlier libraries contain 4,666 or 4,667 molecules, assigned by chemistry before scoring. The four later libraries retain the existing 4,581, 4,582, 4,580 and 4,580 rows. Intervals condition on these graphs. They do not quantify uncertainty under a new draw of libraries. Shuffling donors with the same weight sequences sharply reduces retrieval in all four comparisons.

## Discrimination and scope

For the 4,777 observed opposing pairs in the earlier cohort, the full sign model has .894924 macro within-molecule preference under Dated. Under Guard it has .827526, compared with .783574 for the contact control. This +.043953 contrast gives [.007430, .080476] with framework clustering and [−.075683, .163589] with first-document clustering. The two uncertainty estimates support different levels of confidence. The earlier .853703 result in the preceding archive uses a different exclusion protocol.

A sign model asks which of two recorded assays is positive. It can rank unsupported targets ahead of an active when asked to search the whole catalogue. Under Dated in 2023 the sign-only MAP is .328412. The reporting-aware Independent predictor reaches .569820. The full sign preference and the top-ten censored preference therefore receive separate columns.

These are controlled research arms. The optional edits to the archived v12 lists leave the original v12 orders the strongest MAP rows in that comparison. This study provides evidence about modality and context, with no deployment promotion.

## Archive

- `ranking.tsv` contains 360 distinct policy rows, full measured preference where available and order fingerprints. `NA` marks unavailable observations. Only v12 perturbations receive a nominal original-cohort projection.
- `contrasts.tsv` records changes from the first rule to the second. The blocked study compares Guard against Dated for the same rule. Active and weak paired effects are per-query changes. Their net columns give counts. Column macro averages changes equally over clusters.
- `strata.tsv`, `cohorts.tsv` and `shortlists.tsv` hold subgroup counts, subgroup performance and proposal coverage. The first two use their explicitly named raw or canonical membership definitions.
- `fits.tsv`, `schedule.tsv` and `source.tsv` connect the two dated fits, raw projection digests and schedule to their recorded operating conditions. Repeated fit IDs across rosters denote deliberate model reuse.
