# Transfer of a fixed ranking rule to rebuilt molecular forecasts

29 December 2026 · Four development roles · 18,323 eligible queries

**Question.** Do fixed ranking rules still help when the underlying protein predictions and peer relationships are rebuilt from the original molecules? The benchmark uses 2,117 eligible target proteins. The original 3,532 earlier examples and the protected later query are outside this panel. No reserved independent evaluation was opened.

Selection used reconstructed roles 0 and 1. The recipes, weights, technical inputs and scoring programs were recorded at 13:45:13 UTC in `portable/role_transfer.json`, commit `8e8b17d9b9239fb409f95529eed3f7f01263ce67`. Roles 2 and 3 then provided the fixed-rule transfer check. All four roles belong to an extensively studied development benchmark. The exercise tests transfer to fresh upstream forecasts on the same roster and cannot establish prospective accuracy.

| Fixed transfer, roles 2 and 3 | Original | Reordered | Paired ΔMAP@10 and 95% interval | Active / weak change at 3 | Δpreference |
|---|---:|---:|---:|---:|---:|
| Independent Prediction | .767763 | .768341 | +.000579 [−.000671, +.001894] | +18 / +160 | −.001095 |
| Joint Prediction | .821056 | .821569 | +.000512 [−.000107, +.001208] | 0 / 0 | +.000512 |
| Joint Prediction with community admission | .821303 | .821791 | +.000488 [−.000252, +.001278] | 0 / 0 | +.000108 |

The transfer panel has 9,160 molecules, 7,234 with a measured active and 3,091 with measured active and weak responses. Every interval includes zero. Independent Prediction raised weak exposure at three substantially. Both Joint policies protected the first three positions. All policies preserved each leader and the entire ten-member set. Thus Hit@1, Recall@10 and measured active and weak counts at ten cannot change.

## All roles, including selection

On 14,631 positives among 18,323 eligible queries, Independent Prediction increased from .770857 to .771726, Joint from .826475 to .827052, and Joint with community admission from .826599 to .827115. At three the Independent rule gained 33 measured active and 185 weak contacts. Its measured active–weak preference fell by .000792 on the 6,119 mixed responses. The respective Joint preferences improved by .000541 and .000358. These all-role summaries include inputs used for recipe selection.

The figures are conditional on the observed upstream forecasts and library membership. AP@10 credits recovered actives with precision at their ranks and divides by the full eligible active count. The mean uses positive queries. Preference gives each mixed query equal weight and assigns half credit to missed pairs. The intervals above are percentiles from 4,096 paired resamples of the chemical groups containing positive queries. The 32,768 paired group sign flips and three-way Holm adjustment operate within each reported panel. They do not correct for the broader research programme or the dependencies between Joint peers.

## Reproduction and limits

From the ranking studies directory, run `python study_v18/verify.py` with NumPy, SciPy and the preceding study indices available. This checks the source and evidence digests, the metric self-test and the aggregation. Private molecular inputs and fitted weights are needed to regenerate the original forecasts.

- `headline.tsv` reports role, panel, assay counts, paired changes and uncertainty for all 21 comparisons. Read role strings as text, preserving leading zeroes.
- `curves.tsv` gives 1,680 paired changes over ranks and subsets, including favourable and unfavourable turnover.
- `checks.tsv` links each independent software replay to its sealed forecasts. With the same upstream features the CPU reader reproduced 549,690 ordered positions exactly across all twelve route/role combinations. The integer width columns distinguish equivalent representations of query indices.

Recomputing upstream molecular features under a different platform can alter the ranking. The primary evidence uses the Windows role-two encoding. The supplementary cross-platform diagnostic is separate, with no substitution of the more favourable host. No deployment default changes follow from this study.
