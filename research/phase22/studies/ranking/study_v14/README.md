# Assay history, receptor relationships and learned candidate ordering

All results use open development examples. Protein identifiers remain on the original 2,117-eligible-target axis. The full master catalogue has 2,637 positions and the final target budget is ten. The comparisons hold target eligibility and the individual cohort fixed. No reserved outcomes enter a fit or a readout.

## Historical transfer

The target-specific search considered all 2,117 receptors before issuing a 32-target list. Models trained through 2022 on first-report examples from 2012 onward ranked the identical nominees. The 2023 panel contains 32,666 first-report identities, including 25,379 with an active interaction and 2,664 with measured opposite signs. The later panel contains 18,323 eligible original queries, with 14,631 positive and 6,119 mixed. The key `2024` identifies this later cohort. It makes no precise claim about assay dates.

| Increment on the same 32 nominees | First reports, ΔMAP@10 | Later eligible, ΔMAP@10 |
|---|---:|---:|
| Richer assay history over the reduced similarity inputs | +.016314 [.012505, .020284] | −.000237 [−.011731, .008946] |
| Sequence, domain and function correspondence over history | +.002564 [.000463, .004626] | +.002937 [.000276, .005663] |
| Aligned correspondence over support-stratified reassignment | +.000907 [−.000941, .002756] | +.002748 [−.000146, .005803] |
| Joint Prediction with chemistry-based peers over the preceding aligned Independent Prediction | +.008114 [.004550, .011749] | +.018872 [.012760, .026143] |
| Aligned correspondence over reassignment in Joint Prediction | −.002394 [−.004662, −.000433] | +.002618 [−.000822, .006340] |

These are the `blend` policies in ListD and ListE. Intervals use 4,096 paired resamples of molecular frameworks in the first panel and chemical groups in the later one. The reassignment control permuted the 720-component receptor representation inside 24 groups of similar historical support. Survey observations and nomination were unchanged. The reduced similarity policy retains signed chemical evidence and conditioned nomination. Consequently these contrasts measure particular feature contributions. None estimates the effect of removing all biological or pharmacological evidence end to end.

The incremental graph terms raised Independent MAP against the history model. Their effect against reassignment is less certain. In the first panel the matched history-to-aligned change also lost 15 active and added 38 weak contacts at ten. In the later panel it gained 101 active and added 192 weak contacts. Adding peer context to the aligned model gained 186 active and 343 weak in the first panel, and 192 active and 15 weak in the later one. The Joint comparator used chemistry-only peer construction on synthetic libraries in 2023 and the four historical submitted libraries later. Its ingredients also include older list and peer scores, so it represents a broader change than toggling a single message channel.

The historical fit cutoff and the donor cutoff differ on this later panel. ListD and ListE fit through 2022 but expose available pre-panel evidence through 2023 to the later receivers. ListF fits through 2023 as well. The historical register resolves conflicts over its fixed curated period. Independently reconstructed as-of clocks and scaffold exclusion are evaluated separately.

## Adapting the archived ten-target lists

The anchor policies are v12 Independent `top03` and Joint `ctrlF`. Their original MAP values are .7795250941 and .8245255680, respectively. Only the 18,323 eligible later rows may change. For an original-panel result, add the resulting change in the sum of AP to the corresponding anchor using 18,164 positive queries as denominator. The other original rows, including the existing veto, remain fixed. Later-only MAP, Hit@1, Recall@10, measured preferences and return counts are reported on their own original denominators.

The assay-history and graph features support four kinds of development adaptations. LabA extends an earlier 26-candidate slate to 32 with historical expert scores. LabB adds set attention. ArenaA evaluates fitted pairwise challenges across every unordered pair of 32 positions. CoalA uses a second neural model with feature families, gated evidence reliability, a differentiable approximation to AP and a separate measured-weak penalty. Its joint and individual roles are trained separately, excluding the role being scored. The reports explore many related policies on development outcomes. Their leading rows and subgroup intervals are descriptive. Their application to the archived lists does not establish the same gains for raw-input inference.

| Later development change from v12 | Original MAP@10 | Later ΔMAP and 95% interval | Active / weak change at 3 | Active / weak change at 10 | Mixed preference change |
|---|---:|---:|---:|---:|---:|
| Independent, CoalA `compose_tempered_expert_93_3_recovery` | .779861 | +.000417 [−.000166, +.001033] | +9 / +97 | +6 / −19 | −.001012 |
| Independent, ArenaA `equilibrium_candidate_3_84` | .779707 | +.000226 [−.000073, +.000540] | 0 / 0 | 0 / 0 | +.000458 |
| Independent, CoalA `single_several_0_4` | .779576 | +.000063 [−.000027, +.000156] | 0 / 0 | +8 / −1 | +.000211 |
| Joint, CoalA `compose_mixed_broad_93_3_order` | .824970 | +.000551 [+.000004, +.001263] | +39 / +70 | +7 / −14 | −.000395 |
| Joint, CoalA `tempered_broad_280_1` | .824612 | +.000107 [+.000007, +.000293] | +3 / −2 | +7 / −24 | +.000204 |

The two MAP leaders maintain the existing first prediction. Both improve top-ten composition while returning more measured weak targets within three. The last Joint policy changes 147 molecules and improves all three recorded count or preference comparisons without changing leaders. The strongest numerical gains are small, especially relative to the amount of development selection. A near-zero lower bound across many tested policies cannot establish superiority.

## Record and verification

Use `python study_v14/verify.py` from the ranking directory with the neighbouring source bundles and evidence packets present. The verifier checks forecasts, eligibility, arithmetic, sample sizes, counts, digest links and selected policy identity offline. Individual structures, assay contacts and model weights are absent from this public packet. Recomputing predictions requires the authorised private assets referenced by the associated checksums.

The three `clock_*.tsv` tables give configurations, absolute results and paired changes by split and dependence unit. In `clock_contrast.tsv` each count field is a change in the number of observed contacts. The interval refers to the change in MAP. `ceiling.tsv` gives the nomination limits with oracle ordering. `policy.tsv` lists every named adaptation, including duplicate forecasts and unsuccessful trials. `selection.tsv` gives paired chemical-group bootstrap bounds for the winners of each stated selection rule. Count changes are signed so an increase in weak contacts is undesirable. All MAP and recall denominators exclude queries with no observed active. The field `choice` gives each mixed molecule equal weight, assigning half credit when both opposing targets are omitted at ten. Unreported associations never count as measured weak responses. Missing statistics appear as NA.
