# BioSNAP held proteins • Precision, recall and the cost of a prediction

**AIGIS recovered 208 additional reports and selected five additional sampled non-reports relative to historical Komet.** The B calibration repeat reached .948969 precision and .678045 recall at its own validation threshold. The precision difference of 0.36 percentage points remains uncertain. The recall and within-protein ordering gains are clearer. Changing which proteins enter the reference bank materially changes the result.

[Core scoreboard](guardRepeatA/summary.tsv) · [Paired effects](guardRepeatA/paired.tsv) · [Resources per prediction](guardRepeatA/opportunities.tsv) · [Every training bank](guardRepeatA/volume.tsv) · [Reproduction](../../../studies/support/README.md)

All results concern **previously reviewed F5 development data**. The assessment includes 2,578 reported associations and 2,762 sampled non-reports across 436 held proteins and 2,882 molecular connectivity groups. A sampled non-report cannot establish biochemical inactivity. No separate independent assessment or production route enters this study.

## What improved

Each method maximises its own Matthews correlation coefficient (MCC) on the same 2,768 validation pairs. When cutoffs tie, choose the highest. Include the whole tied score group at the selected cutoff. The last column changes the question to a common retrospective budget of 1,629 calls.

| Method | Reports / calls | Precision | Recall | MCC | AUROC | Reports at 1,629 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Komet, three starts | 1,540 / 1,629 | .945365 | .597362 | .613342 | .873973 | 1,540 |
| Earlier B, six eligible references | 1,795 / 1,905 | .942257 | .696276 | .684769 | .921718 | 1,570 |
| Original B, grouped validation choice | 1,771 / 1,874 | .945037 | .686967 | .680221 | .921773 | 1,572 |
| Original B, full correction after inspection | 1,759 / 1,856 | .947737 | .682312 | .679139 | .919173 | 1,565 |
| **B repeat, full correction** | **1,748 / 1,842** | **.948969** | **.678045** | **.677006** | **.921326** | **1,565** |
| B repeat, half correction | 1,772 / 1,873 | .946076 | .687355 | .681469 | .922698 | 1,571 |
| A repeat, full correction | 1,844 / 1,998 | .922923 | .715283 | .681059 | .910058 | 1,560 |

The repeat averages nine combinations of new calibration partitions and training seeds, all evaluated on the same development records. Its full B correction replaced 147 Komet choices with 360 others. It gained 302 reports and lost 94. It gained 58 sampled non-reports and lost 53. These are paired observations, so subtracting the marginal counts conceals substantial changes in which pairs were selected.

### How certain are the gains?

The following differences subtract historical Komet from B at full correction. Intervals are nominal paired 95% intervals. Precision and recall use 4,096 crossed product-bootstrap draws over molecular connectivity and protein identity. The other rows use paired influence estimates with both grouping axes. Within-group statistics average comparisons among groups containing both classes.

| Measure | Difference | 95% interval |
| --- | ---: | ---: |
| Precision, fixed thresholds | +.00360 | −.01708 to +.02487 |
| Recall, fixed thresholds | +.08068 | +.04533 to +.12543 |
| Precision, thresholds chosen again in each draw | +.00360 | −.07971 to +.03284 |
| Recall, thresholds chosen again in each draw | +.08068 | +.02809 to +.23848 |
| MCC | +.06366 | +.03480 to +.09253 |
| AUROC | +.04735 | +.02956 to +.06515 |
| Average precision | +.03664 | +.02102 to +.05226 |
| Ordering within 422 mixed proteins | +.05621 | +.03247 to +.07996 |
| Ordering within 770 mixed molecular groups | +.01282 | −.01243 to +.03807 |

Both precision and recall improve in 63.5% of fixed-threshold draws and 37.0% of threshold-reselected draws. These fractions describe resampling stability. External superiority remains uncertain. At a fixed 1,629 calls, the B repeat recovers 25 extra reports [−5.43, +111.84]. The [earlier support average](../../f5/RESULTS.md) already recovers 1,594 at this workload. Retain that earlier score for a fixed-size follow-up list. The B repeat is most interesting as a stricter classifier.

## What was chosen and when

The [first correction study](guardA/metrics.tsv) asked if the identity of the removed evidence mattered. Its specified B veto reached .936901 precision and .719938 recall. Removing the information linking specific omissions to the score changed only three calls in and three out, gaining one report overall for the simpler arm. The original grouped validation procedure selected a half correction using only the distribution of model margins, without linking deletions to individual supports. That selected rule missed Komet precision by .000328. The full score-only correction became a lead **after inspection**.

We specified full B correction as the primary follow-up and the half correction and A allocation as checks before grading the [replication grid](../../../studies/support/REPEAT.md). Of nine fresh settings, three full B corrections and two half B corrections improve both metrics. None of their A counterparts do. One correction cell uses three fitted calibrators. The nine-cell average uses 27. The cells share data and training references, so this is a sensitivity study. See [every cell](guardRepeatA/metrics.tsv) and [crossing counts](guardRepeatA/crossings.tsv).

For the original B full correction, [deleting one group at a time](guardA/group_deletion.tsv) left both gains intact for all 436 assessment proteins and all 2,882 assessment molecular groups. Removing a single validation protein and choosing the threshold again erased at least one gain for 27 of 1,201 groups. These deletion diagnostics describe the original three-correction model. The interval table above describes the later 27-correction model.

## Were the opportunities equal?

The validation and assessment predictions in each AIGIS direction receive six legal banks per pair. Each bank uses two training objectives and three starts. The outer bank omits the receiving protein’s entire hash group. Each of the five others drops a second group from a different assignment. The 25 double omissions are shared between A and B. No prediction uses training or calibration labels for its own receptor. Receptors can differ in how much transferable support they retain.

| Source | Outer training rows | Five additional banks, rows each | Mean rows per received bank, validation / assessment | Validation pairs with the same protein in base training |
| --- | ---: | ---: | ---: | ---: |
| A | 15,134–16,205 | 11,427–13,482 | 12,890.86 / 12,904.08 | 0 |
| B | 14,848–16,221 | 11,427–13,482 | 12,865.53 / 12,925.01 | 0 |
| Historical Komet | 19,375 | None | 19,375 / 19,375 | 2,767 |

The number of legal banks is equal across panels within AIGIS. The mix of eligible protein blocks differs, causing the small differences in mean training volume. The B learner starts with the smaller of two conservative margins. Each margin averages 18 estimates and subtracts one population standard deviation. Corrections use 29 summaries of those estimates. Each correction learns on 2,560 training pairs from other receptors omitted by the same base banks. The nine-cell average uses 27 corrections for every validation and assessment pair.

Historical Komet used all 19,375 readable training rows, with one objective and three starts. Its first start selected 10⁻⁵ regularisation by validation average precision from 14 choices. It shares the assessment panel and MCC threshold rule. It has different features, number of fits, training volumes and validation protein exposure. The historical comparison therefore cannot isolate a model-family effect. A separately refitted Komet with matched reference identities constitutes another comparison.

## Other mechanisms that mattered

* **Protein similarity explains where precision is lost.** Below .15 nearest training-receptor affinity, Komet selects eight of 1,384 records and recovers eight of 390 reports. Neural support selects 236 and recovers 164. That stratum accounts for −.02822 [−.04643, −.01444] of the neural model’s total −.03446 precision change. At affinity .45 or higher, neural support recovers 1,272 of 1,460 reports against 1,153 for Komet. Recall gains .08151 [.03850, .12808] and precision changes +.00384 [−.02128, .03121]. This is an exploratory partition with the original cutoffs fixed. [Stratum decomposition](confidenceA/decomposition.tsv)
* **Explicit report contrast helps a weaker learner.** Adding two conditional normalisers over observed reports improves AUROC from .80902 to .84006, a gain of .03104 [.01185, .05023]. Ordering improves .05236 within molecule and .04220 within protein. Absolute performance remains below earlier tree models. [Matched objective comparison](densityA/pairs.tsv)
* **Targeting early recovery offers limited extra value.** With 750 previous fits reloaded and 375 residual fits trained, mean recall through the first 5% of sampled-pair selection is .64135, compared with .54066 for Komet. The matched binary correction scores .64378. The difference against that binary control is −.00243 [−.01759, .01097]. At 1,629 calls the early correction yields 1,588 reports, six below the earlier support average. [Early recovery](rankA/partial_pairs.tsv)
* **Corroboration is too costly in recall.** Requiring molecule-conditioned support across distinct receptor groups gave .942658 precision and .682312 recall under grouped selection, compared with .942257 and .696276 in the corresponding earlier B classifier. [All corroboration rules](corroboratedA/metrics.tsv)

## Use and verification

The [manifest](manifest.json) indexes all released aggregate files, original decision seals and replay hashes. Numerical checks cover seven score archives and every aggregate table. Some historical `matched.tsv` files inherited an incorrect generic role label. Released versions use the corresponding study’s own role from `metrics.tsv`. The [normalisation code](../../../studies/support/checked_roles22.py) leaves every numerical field intact. All uncertainty is conditional on earlier trained scores and development choices. The reserve remains closed.
