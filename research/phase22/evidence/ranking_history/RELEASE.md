# Which assay information survives a matched comparison?

Phase XXII development evidence, 29 December 2026. This release extends [the score controls](../ranking_assays/RELEASE.md) and records unsuccessful specialist networks alongside positive findings. Production orders and independent evaluations remain untouched.

## Biological assignment helps most on distant chemistry

The graph fit used 934,782 distinct historical molecules, 1,913,005 target records and eight prediction heads. The training split excludes all registered identity components shared with either development clock. Our response measure asks how often a measured active outranks a measured weak association for the same compound, with half credit for ties. Each molecule receives equal weight after averaging its opposite-sign contrasts.

| Model | All mixed molecules | Distant chemistry | Reversible receptor pairs |
|---|---:|---:|---:|
| Aligned protein channels | .83319 | .85747 | .84375 |
| Same procedure without structured protein channels | .75100 | .62410 | .80854 |
| Reassigned within 24 historical support strata | .74002 | .63694 | .85010 |
| Aligned, C/P history alone | .82270 | .82778 | .84360 |
| Aligned, documented-date sensitivity | .78865 | .73041 | .84900 |
| Previous response specialist | .81627 | .77738 | .81619 |
| Molecules | 6,119 | 1,667 | 3,760 |
| Contrasts | 10,753 | 2,857 | 5,215 |
| Chemical groups | 246 | 70 | 134 |

On the inherited chemical similarity below .4, assignment beats support-matched reassignment by **.22052** [.01542, .42562]. Removing the three groups with the largest positive contributions leaves +.05919. The difference against channels disabled is .23337 [.01638, .45035] and falls to −.02416 under the same deletion test. Across all mixed molecules the difference against reassignment is +.09316 [−.03108, .21741]. On receptor pairs observed in both directions within development, that contrast is −.00635. The evidence supports an assignment effect for difficult chemistry, with substantial dependence on the families represented. It does not establish a universal response advantage.

The disabled model retains receptor identity, chemical inputs and assay history. This contrast measures the structured protein channels conditional on those inputs. The documented-date analysis retains 787,533 molecules. Additional-source compound dates can be less precise than individual assay dates. A gain from adding those sources remains uncertain. See [fits](history.tsv), [all contrasts](aligned.tsv), [receptor-pair means](aligned_roles.tsv), [global and per-receptor AUROC](aligned_roc.tsv) and [35 diagnostic groups](series.tsv).

## Legacy heads and the graph complement each other

A prior model family supplies nine conditional sign logits and two report logits for both current ten-target lists of each of 18,323 eligible later compounds. The same pooling code scored every requested measured association. Every one of the 25 pooling rules agreed at 46,914 overlapping list positions. Each rule was combined with nine position treatments per mode, including order-preserving options. Historical score extraction received unsigned target addresses only. None of the new responses trained on those measurements.

The initial column below is the best applicable previous result among the corresponding [version 8 methods](../ranking_assays/matched_scores.tsv). Both columns use exactly the same observations and allow metric-specific selection.

| Prediction and metric | Prior best | Extended best | Difference [paired 95% interval] |
|---|---:|---:|---:|
| Independent, pooled AUROC | .842636 | .850969 | +.008333 [−.000628, .017294] |
| Joint, pooled AUROC | .852275 | .858202 | +.005927 [−.002279, .014134] |
| Independent, mixed AUROC | .880254 | .890624 | +.010369 [−.007702, .028441] |
| Joint, mixed AUROC | .899969 | .904892 | +.004923 [−.005532, .015377] |
| Independent, within molecule | .901884 | .904668 | +.002784 [−.004088, .009657] |
| Joint, within molecule | .914875 | .917226 | +.002352 [−.002347, .007050] |

Pooled AUROC uses 18,125 active and 13,099 weak measurements. Mixed AUROC uses 7,617 active and 8,447 weak measurements on the 6,119 mixed molecules. Both address classification. Within-molecule concordance weights those 6,119 molecules equally. No unknown interaction counts as weak. Intervals use the inherited chemical groups with paired influence estimates and omit search multiplicity. These are descriptive development results.

The strongest pooled operator in both modes adds 2.1 times reciprocal rank to a mixture of historical and legacy sign logits. Unlisted candidates contribute zero reciprocal rank. A report propensity logit sets the historical weight between .30 and .70. Mixed and within-molecule optima use different position treatments. The models provide scores for a requested molecule and receptor. An unordered classification statistic cannot be interpreted as an improvement to the published top ten.

To assess selection sensitivity we picked the best operator on three roles and applied it to the omitted role for each method family, cycling through four roles. No chemical group crosses the four roles. This does not undo development choices that preceded the comparison. The Independent mixed result falls to .860370 against .874832 and within-molecule to .889057 against .896261. Joint mixed remains .888228 against .877656 and within-molecule .905822 against .894818. The comparisons are sensitive to operator selection. Mixing scores across roles also affects between-molecule calibration.

[Full score inventory](decisions.tsv) · [Selected operators](selection.tsv) · [Role effects](held.tsv) · [Direct paired contrasts](comparisons.tsv). A selection role of −1 uses all development examples. The sign arm called `none` is an archived model identifier.

## How far this transfers to the original ranking

The [fixed-membership comparison](reranking.tsv) covers 182 policies per mode. On 21,856 queries, including 18,164 positives used by MAP@10, the best exploratory change in Joint Prediction is .82206813 to **.82221953**. The legacy-observed policy changes 27 leaders, for five more actives and five fewer measured weak leaders. The incremental .00015140 [−.00041306, .00071586] depends on a small number of examples. Independent Prediction moves from .77678049 to .77679426 under a separate rule. Membership stays fixed. Both comparisons preserve one protected later row and 3,532 earlier rows. They do not replace earlier results or justify promotion.

## Contrasts that did not transfer

Twelve specialist networks trained on 440,759 disjoint C/P molecules and 690,642 observations. The explicit paired loss reached .68325 on mixed molecules and .46069 for distant chemistry. Removing that loss reached .76565 and .64207. Neither beat the larger generalist. The direction-reversal analysis remains useful because repeated receptor pairs can reward global response frequencies. See [fit manifest](matched_fits.tsv), [contrasts](matched.tsv), [pair tests](matched_roles.tsv), [AUROCs](matched_roc.tsv) and [standalone retrieval](matched_retrieval.tsv).

[Evidence hashes](evidence.json) · [Source packet and checks](../../studies/ranking/study_v9/README.md)
