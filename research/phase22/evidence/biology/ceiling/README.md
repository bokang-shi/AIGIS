# How much room remains at each ranking decision?

On the original development benchmark the largest part of the ordering gap is the first choice. For Independent Prediction, sorting everything below the first target perfectly can add at most .02606 MAP. Allowing the first target to change as well releases a further .06116. The same two values are .02156 and .04852 for Joint. This is a diagnostic using the known answers, not the performance of a trained model.

The Independent list starts from the [full replay](../replay/README.md), and the Joint list includes the best [early exchange](../early/README.md), giving .780077 and .825153 MAP@10. Every calculation uses the same eligibility, the full active denominator and the same 18,164 positives. At levels above the returned ten, new evidence is eligible only for the 18,323 mutable later queries. Therefore the last two columns below apply to a cleaner assessment of where additional proposals can help.

| Ceiling increment | Original Independent | Original Joint | Later Independent | Later Joint |
|---|---:|---:|---:|---:|
| Observed MAP@10 | .780077 | .825153 | .775009 | .830584 |
| Within-ten order after first | .026061 | .021556 | .027154 | .021675 |
| First target also free | .061157 | .048516 | .064462 | .048962 |
| Additional 26-candidate panel | .024719 | .013760 | .030687 | .017083 |
| Nested candidates | .027541 | .019205 | .034192 | .023843 |
| Eight historical models | .013881 | .008766 | .017233 | .010882 |
| Outside the assembled pools | .066386 | .062865 | .051252 | .046959 |
| Ten-slot limit | .000178 | .000178 | .000011 | .000011 |

For a query with M active targets in the reference and c retrieved, unrestricted perfect order is c/M. If the first target is inactive or unmeasured and must remain in position, the maximum is the sum of j/(j+1) from j = 1 through c divided by M. In each successive pool with u unique known actives, perfect selection and ordering give min(10,u)/M. Capacity losses remain when M exceeds ten. The components plus actual MAP sum to one for every positive query. The final gap outside the proposals includes earlier rows that were intentionally excluded from pool augmentation on the original benchmark.

## Nomination versus admission

The 18,323 eligible later rows contain 18,125 active interactions. The full union includes the original ten, the [26-contender study](../../../studies/ranking/study_v12/README.md), only the correctly held role of the nested model (up to 72 nominations), and 24 unrestricted nominations per additional historical model. Only one copy of each unique candidate counts. Exclude the reassignment control, all forced probe columns and the nested forecasts of other roles. Cumulative marginal amounts depend on the sequence of additions. Use [the separate increments](sources.tsv) to compare contributions against an identical base.

| Later query scope | Independent | Joint |
|---|---:|---:|
| Already active in ten | 15,460 | 16,138 |
| Also in the 26-candidate union | 16,099 | 16,505 |
| After including nested proposals | 16,815 | 17,038 |
| Active in any offer | 17,140 | 17,242 |
| Additional actives available for admission | 1,680 | 1,104 |
| Actives missing from the complete pool | 985 | 883 |
| Unique offers in the complete pool | 2,531,157 | 2,552,280 |
| New hits possible on queries without any | 1,089 | 645 |

The nested model alone contributes 1,302 or 861 additional observed actives, and also exposes 2,783 or 2,468 additional weak interactions. The chemistry arm of the historical model contributes 570 or 349, versus 489 or 303 from the common model, at similar candidate cost. These comparisons ask which source is complementary to an existing list. They do not identify the best stand-alone predictor.

## Which proteins and series?

On later rows, kinases account for 36 of 61 extra active returns at ten for Independent Prediction versus Phase XX, and 206 of 216 for Joint. Another 879 and 623 missing active kinase pairs respectively are already present in the expanded pool. For transcription factors, increasing from 188 active recoveries in Independent Prediction to 331 in Joint leaves only four non-returned actives available in the Joint proposal set. The groups share molecules. Their marginal counts should not be added across axes.

The family and support categories are inherited from the frozen development archive. In the 1–5 support bin both modes retrieve 11 of 24 active measurements, with all remaining 13 outside the assembled nominations. The archive's support field and later candidate eligibility use different evidence vintages. A support label of “none” is not proof that a receptor has no training evidence in all studies. For [every family, support band, active and weak outcome](strata.tsv) the paired interval on the change in inclusion rate clusters by chemical group. These intervals exclude model search.

## Reproduction

The [diagnostic script](../../../studies/biology/ceilings22.py) uses the existing private held-role offers, direct replay and signed exchange receipt. Run it with the private runtime mounted, `AIGIS_PRIVATE` set, and one unused alphanumeric output name. It generates the [cumulative candidate sets](ladder.tsv), [component estimates](decomposition.tsv), [pair outcomes](pairs.tsv) and [receipt](verified.json). The [individual proposal sources](sources.tsv) and strata are complements to the cumulative sets. The source arrays stay private. No fitting, threshold setting or independent evaluation is performed.
