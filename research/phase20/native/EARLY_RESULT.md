# Direct prediction across both original populations

[The plan](EARLY_PLAN.md) specified the role omissions, feature controls, objectives and 13 decisions before the earlier fits. These experiments use only the restricted historical chemistry banks and the training roles of the same clock. Each model scores all 2,117 eligible receptors. No ranking, activation, proposal or selected calibration coefficient from the legacy 72-candidate model enters this comparator. These are retrospective grouped development comparisons. They cannot establish an independent external validation result or a publication cutoff for the B and W records.

The earlier bank contains 794,027 representative molecules after screening. Training for each of the four earlier roles used only the other three roles. The late predictions are the previously signed 18,323 role-excluded results. Fourteen earlier identity alerts and one later alert were excluded from evaluation. AP includes every measured active for a query, even one earlier active outside the eligible target axis. That query receives zero AP in every ordering. Active and weak counts include all eligible queries.

| Population | Queries | Positive queries | Assigned MAP@10 | Reassigned MAP@10 | Difference and paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier | 3,518 | 3,518 | .686490 | .689294 | −.002803 [−.007876, .002269] |
| Later | 18,323 | 14,631 | .608178 | .585896 | +.022282 [.011795, .032770] |
| Pooled | 21,841 | 18,149 | .623358 | .605939 | +.017420 [.008747, .026093] |

The assignment advantage comes from later queries. On the earlier cohort, the assigned list beat the report-only model by .011156, but reassigned signals were at least as competitive. The earlier conditional model achieved .697732 mean within-query AUROC across 360 queries with both signs on the eligible axis. Reassignment gave .662409, a paired difference of .035323 [−.002137, .072783]. The signed effect is uncertain under this earlier reference mask.

The pooled assigned model returned 10,539 active and 1,318 weak first choices, with 16,929 active and 6,169 weak entries at ten. Its reassignment returned 10,036 and 1,761 at one, then 16,845 and 6,667 at ten. The prespecified mixture reached .626869 versus .609444 for its reassignment. Its .003511 change from assigned alone had interval [−.000654, .007675] and cost 327 more weak entries at ten. Keep the assigned model as the primary control. The cleaner full-catalogue comparison does not approach the historically tuned benchmark ranker.

## Inputs, replay and exceptions

The first three fingerprint views matched exactly, including the 2,048-bit primary. Both atom-pair and torsion descriptors differed on 888 earlier structures. Removing stereochemistry reproduced the legacy secondary vectors in the dedicated check. Primary results use fresh chemistry. The historical secondary descriptors supply a paired sensitivity analysis only. The new descriptors changed earlier assigned MAP by +.003936 [.000882, .006990]. They changed mixture MAP by +.003059 [−.000332, .006451].

The [earlier fitting worker](earlier_fit20.py) ran 16 fits under 344013, release `a42f710948fd0f1d`. A pre-issue check incorrectly required report and active-only loss weights to match, even where the sole active lay outside the prediction axis. [The corrected check](earlier_receipt20.py) preserves all outputs of these fits and validates identical observation hashes per role, matching weights across the active-only objectives, and support for the report task. No fit changed. A separate evaluation guard also assumed that every occurrence was predictable. [The corrected evaluator](earlier_total20.py) retains that off-axis active in the denominator and restricts the sign analysis to scored cells. It reuses the originally issued orders.

The [raw earlier API](earlier_live20.py) reproduced all 983,083,992 values of the chemistry census and tested each role on singletons and duplicate, permuted inputs against all 13 orders and eight scores. The opportunity gate must still run before any use. Role sizes were 876, 882, 880 and 880.

| Signed product | Job and release | SHA-256 |
| --- | --- | --- |
| Earlier census | 343418, `7b3ab63a8c6b7129` | `de2eb42e298608411fedaa61c3e5dc918fc04498adc4c5e5a5aaa52b08ffec9b` |
| Earlier issue | 344064, `e3abb731e0a04ef9` | `9b855732368c27a7ad745877d6604c98841f73746ab18785aeb8cd5bed2426d7` |
| Later issue | 343411, `3953a26792e2f1cc` | `e047c16f9581d820153614e315b12bbfded411a2ec685dfc4e80e5c07ec58366` |
| Paired assessment | 344087, `fa0ea67a45b4f856` | `bfbfa6987ce30d449b22eb4726978a2894ea9e74dd7a40fa1e1eea8332bd32b9` |

[All methods](evidence/carrier_temporal_metrics.tsv) · [Paired results](evidence/carrier_temporal_paired.tsv) · [Individual roles](evidence/carrier_temporal_folds.tsv). Intervals use study clusters and are exploratory.
