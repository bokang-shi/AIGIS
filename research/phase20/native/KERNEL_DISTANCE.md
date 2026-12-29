# Distant ligands and target coverage

The [protein relationship comparison](RECEPTOR_ABLATION.md) recovered extra reported actives at ten, especially among ligands dissimilar to prior actives on the same target. It did not move more of those distant active pairs into first place in the two matched comparisons. A substantial share of the extra reports at ten were weak measurements.

The unit here is a **measured molecule–target pair**. The distance for an active or a weak record is the highest Tanimoto similarity of its primary molecular fingerprint to any historical active at that receptor. One query may contribute to several intervals. Historical support is the count of prior active molecules at the receptor. The mixed B, C, P23 and W experiment included historical support for every measured later target. This analysis provides no zero-shot result.

## Where targets changed

The 18,323 eligible later molecules had 18,125 active and 13,099 weak records. Of these, 4,263 active and 5,274 weak pairs had similarity below .30. The historical distance routine also reproduced the earlier clock and the original total of 5,266 distant active pairs. Only the later molecules enter the comparisons below. All use the model's original 112 proposals.

| Contrast below .30 | Δ active / weak first | Δ active / weak in ten | Contribution to Δ MAP | 95% interval |
|---|---:|---:|---:|---:|
| Annotated − permuted | −8 / −3 | +176 / +108 | +.001993 | [−.000096, .004082] |
| Aligned − shuffled | −6 / −3 | +187 / +56 | +.001815 | [−.000021, .003650] |
| Aligned − assay | +22 / −4 | +198 / +13 | +.002804 | [.000766, .004842] |
| Retained − direct | −2 / +5 | +317 / +208 | +.004084 | [−.000359, .008526] |

Annotated minus permuted gained 202 actives at ten overall, of which 176 were in the distant band. The net first-choice gain of 32 across all distances comprises −8 below .30, +16 at .30–.50, +39 at .50–.70 and −15 from .70 up. Among the distant pairs, the gain at ten persisted when final selection was restricted to targets available to **both** models, with 163 additional actives and 85 additional weak returns. With assay-panel evidence the corresponding restricted gains were 186 and 47.

Each reported active contributes its precision at the actual returned rank divided by the molecule's full active count. The sum within each band is divided by **all 14,631 positive molecules**. Thus the row above for annotated versus permuted contributes .001993 to the total .004373 MAP difference. A target hidden below tenth contributes zero. Each interval includes all positive molecules, zero contributions outside the band and connected-group dependence. These intervals are descriptive after inspection, with no multiple-testing correction. The [event table](evidence/axis_history_events.tsv) includes both nomination policies, all similarity and count strata, gross gains and losses and the paired intervals.

## Historical support

Across all distances, 13,931 active and 9,333 weak events came from targets with at least 500 historical active molecules. These targets account for 153 of the 202 net extra actives and 165 of the 114 net extra weak records in annotated versus permuted. In the 100–499 band there were 55 fewer weak returns. For retained versus direct, the highest support band supplied 347 of 405 additional actives and 261 of 281 additional weak returns.

The joint breakdown below restricts the comparison to pairs below .30. Counts are measured pairs. The effect columns are changes among the ten returned targets.

| Prior active molecules | Active / weak records | Annotated − permuted | Aligned − shuffled | Retained − direct |
|---|---:|---:|---:|---:|
| 1–19 | 546 / 316 | +15 / +4 | +4 / +4 | +13 / +7 |
| 20–99 | 609 / 303 | +1 / 0 | +1 / +1 | 0 / −2 |
| 100–499 | 852 / 1,220 | +20 / −64 | +31 / −36 | +27 / −8 |
| 500 or more | 2,256 / 3,435 | +140 / +168 | +151 / +87 | +277 / +211 |

The highest-support band contains 53% of distant active records but supplies 80% of the annotated-versus-permuted improvement at ten on distant actives. In that band 27 targets contributed a positive net active gain. Omitting the single largest contributor still leaves +82 net actives. In the lowest band only two targets made a positive contribution and the net gain falls to zero upon dropping the largest contributor. These are count diagnostics after issuing the forecasts. No omitted-target model was fitted.

**The strongest evidence concerns chemical novelty at previously well-studied targets.** The substantial weak cost supports reporting a recovery versus weak-return tradeoff. The sparse-target observations are too concentrated for a general sparse-target claim. See the [crossed counts](evidence/axis_cross_bands.tsv), covering every method pair, original and shared nominations, and both sides of the .30 threshold.

## Verification

Job 346444, source 8742156d4d453b58, used the same [historical distance routine](../biology/attribution20.py) and [integer kernel](../biology/closest20.cpp) as the earlier protein experiment. It computed 82,834,106 later candidate-to-history similarities and 13,023,757 earlier ones. A scalar comparison checked 80 records on each clock. The two clocks' 37,401 measured events had to match the entire positive and weak inventory. Job 346462, source 72c66dd32a6a7990, reproduced those distances and required the same checksum before the crossed analysis. No individual identities or SMILES are included in the [first receipt](evidence/axis_history_summary.json) or the [follow-up receipt](evidence/axis_cross_summary.json).

Run `python verify_cross20.py` to check the public tables, additivity by similarity and historical count, shared-candidate evidence and the [model comparisons](RECEPTOR_ABLATION.md). The attributed subset effects sum to the overall changes, subject to floating-point precision. No model was selected or updated by this analysis.
