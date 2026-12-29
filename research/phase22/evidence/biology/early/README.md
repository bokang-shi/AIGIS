# Keeping the first target and protecting positions two and three

At three returned proteins, both original MAP leaders recover additional actives and put more measured weak entries into view. A single exchange can remove that second cost in this development set while preserving most of the MAP improvement. These are experimental alternatives. The release retains its installed operators.

## Same queries, same ten proteins

The order changes at most once between positions 2–3 and 4–10. It cannot change the ten-member set or the first recommendation. All 3,532 earlier lists and the protected later alias stay fixed. The original population comprises 21,856 queries with 18,164 positives. Use [the score replay](../replay/README.md) for denominators, other metrics and prior orders.

| Starting policy and exchange | Changes | MAP@10 | Δ active at three vs XX | Δ weak at three vs XX | MAP improvement retained |
|---|---:|---:|---:|---:|---:|
| Independent original leader | 0 | .780077 | +230 | +300 | 100% |
| Independent primary from balanced | 587 | .779622 | +207 | +47 | 94.7% |
| Independent selected exchange | 1,055 | .779666 | +199 | −48 | **95.2%** |
| Joint original leader | 0 | .825050 | +414 | +290 | 100% |
| Joint primary from balanced | 735 | .824625 | +366 | +10 | 96.9% |
| Joint selected exchange | 1,042 | .824936 | +392 | −13 | **99.2%** |
| Joint highest MAP after exchange | 270 | .825153 | +423 | +225 | 100.8% |

The primary procedure in the [plan](../../../studies/biology/EARLY.md) did not eliminate the excess weak returns. The two subsequent selections use the highest MAP in each mode among the average, conservative and single full models that keep at least 95% of the original MAP improvement, recover at least as many actives as XX at three, and return no extra weak cases at three. Retention measures the improvement over XX relative to the original leader. The highest Joint result has a different objective. Its difference from the initial peak was +.000104 [−.000145, +.000353], a small, uncertain change. The improved Joint policy cannot be used to represent a gain from the earlier neural refit in isolation.

| Change against the unchanged MAP order | Independent | Joint |
|---|---:|---:|
| Policy from the target start | `council_120_050` | `mean_080_015` |
| MAP@10 | −.000410 [−.000787, −.000033] | −.000114 [−.000332, +.000105] |
| Active at three | −31 [−60.1, −1.9] | −22 [−57.1, +13.1] |
| Weak at three | −348 [−562.8, −133.2] | −303 [−511.9, −94.1] |
| Measured weak to unmeasured | 363 | 315 |
| Measured weak to measured active | 4 | 0 |
| Measured active to unmeasured | 33 | 30 |
| Unmeasured to measured active | 5 | 10 |
| Measured active to measured weak | 7 | 2 |

These are net changes or direct movements across the depth-three boundary. The majority of displaced weak returns become unmeasured at that depth. A laboratory must still measure them. Lower early exposure is useful when explicit evidence of weak activity is costly, but this intervention does not establish better affinity. The selected counts at depth two still exceed XX by 26 and 43 weak entries. The [complete flow table](flow.tsv) includes unchanged classes. Nominal 95% intervals group chemical series, conditional on the selected policy. They exclude search uncertainty. The weak-count differences versus XX have intervals spanning zero. Relative to the peak orders the reductions are larger.

## Design and reproduction

Within each mode use four sets of held-role forecasts from [study 12](../../../studies/ranking/study_v12/README.md). Each candidate can receive an estimate of being measured weak, a separate active estimate, assay propensity and conditional sign. Use the lower estimate of weak-risk reduction across experts for the conservative policy. Charge for expected active loss, scaled by the reciprocal-rank distance, and for the number of positions crossed. A second policy uses the mean. The rule is fixed within an arm and does not rank queries against one another. Only the submitted Joint library can influence its upstream scores. A threshold applied to these forecasts is a tuning parameter, not a calibrated probability. Dropping downstream protein inputs or reassigning them leaves upstream biological inputs intact.

Both slates and strategies have 72 labelled variants including controls, yielding 288 rows. The [issue script](../../../studies/biology/early_issue22.py) checks the historical fits and locks each decision before the [evaluation script](../../../studies/biology/early_read22.py) opens the reviewed development labels. Earlier development comparisons informed the hypothesis. With the authorised private assets mounted, set `AIGIS_PRIVATE` and run the two scripts in that order with the same fresh alphanumeric name. Compare each resulting order fingerprint. The final operating models, reserved evaluations and raw assets are unchanged.

[Plan and source hashes](issued.json) · [Table hashes](verified.json) · [All policies](policies.tsv) · [Paired intervals](effects.tsv) · [Rank curves and source](../../../manuscript/figures/original/CAPTION.md)
