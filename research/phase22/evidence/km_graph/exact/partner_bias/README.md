# How much of the ordinal advantage remains after centring?

**BioSNAP’s within-protein difference shrinks from +.161165 to +.019816 when both reference scores subtract their own broad partner tendencies.** BindingDB shows a much smaller change. These are comparisons of simple historical prediction mechanisms. They are separate from the neural reference and the fitted predictor’s performance.

[Vector PDF](double_cold_partner_offsets.pdf) · [Vector SVG](double_cold_partner_offsets.svg) · [Underlying experiment](../votes/README.md) · [Historical vote definitions](../../../../studies/km_graph/exact/votes/VOTES.md)

## Figure caption

For each unfamiliar protein, compare the order of a positive compound and a comparison compound. A tie scores one half. Each entity with both outcomes in its held rectangle has equal weight. The benchmark then averages over sixteen rectangles in each of six historical allocations. Both chemical and protein clusters are held out. BindingDB has 14,928 measured pairs, including 5,640 active. BioSNAP has 9,766 pairs, with 5,001 reports and 4,765 sampled nonreports. BindingDB contributes 3,246 mixed protein appearances and 250,081 comparisons over repeated roles. BioSNAP contributes 5,873 appearances and 28,677 comparisons. These counts include repeat assessments.

**A.** Ordinal response asks whether a query is closer to a historical positive than to a comparison partner inside a mixed donor panel. Observation support measures proximity to all tested or sampled historical partners, ignoring signs. The local estimate weights historical donors by reliability and proximity to the proposed conditioning entity. Centring subtracts the same partner’s score calculated with reliability weights alone. Both directions and both similarity definitions are averaged. This subtraction is performed on every pair score before evaluating the rankings. The two centred BindingDB symbols are slightly separated horizontally for clarity. Vertical positions show their actual values.

**B.** The local and centred gaps are ordinal concordance minus support concordance. The reduction is the local gap minus the centred gap. Approximate simultaneous 95% bounds use 48 signed, paired cluster contrasts. A diamond denotes a difference of differences, with its conservative width derived from the sum of the two component widths.

| Within-protein comparison | BindingDB | BioSNAP |
|---|---:|---:|
| Local ordinal | .534485 | .705123 |
| Centred ordinal | .529437 | .663064 |
| Local support | .516496 | .543958 |
| Centred support | .532423 | .643248 |
| Reduction in the gap | +.020974 | +.141349 |
| Simultaneous bounds for the reduction | [−.022085, +.064034] | [+.084588, +.198110] |
| Positive allocations | 5/6 | 6/6 |
| Reduction after dropping the largest allocation effect | +.014896 | +.133322 |

In BioSNAP centring lowers ordinal concordance by .042059 while increasing observation concordance by .099290. The nominal paired intervals are [−.054925, −.029193] and [+.078227, +.120352]. The centred gap’s nominal interval includes zero [−.000408, +.040040]. The reduction is positive even if the six held scores of each pair are averaged before evaluation, where it reaches +.218700.

These historical mechanisms use different donor eligibility and weighting. Their difference cannot isolate response signs alone. A sampled nonreport is not a measured weak interaction. Removing a broad partner effect can suppress genuine compound activity propensity as well as recording bias. This result argues for showing both centring choices whenever comparing evidence mechanisms across the two tasks. It does not show that centring always improves a predictor, or estimate an effect on the separate independent challenge.

## How the intervals are derived

The [points](points.tsv) come from the same retained [BindingDB](../votes/bindingdb/summary.tsv) and [BioSNAP](../votes/biosnap/summary.tsv) summaries. Let R and S be the local ordinal and support concordances, and r and s their centred versions. The [four component contrasts](component_intervals.tsv) are R − s, S − s, r − s and R − r on each of six metrics and two cohorts. The [gap sensitivity table](sensitivity.tsv) recovers the local gap as (R − s) − (S − s), the centred gap directly as r − s, and the reduction as (R − r) − (S − s).

Each component starts from the earlier paired influence interval for the same fitted scores. Recover its standard error by dividing the interval length by 3.92. Use the standard normal quantile at 1 − 0.05/(2 × 48) as the multiplier for all four contrasts on both panels and all six metrics. Bound a difference of two contrasts by adding their half-widths. This gives a conservative envelope without assuming independence or recovering unavailable covariances. The exercise was motivated by the observed development results. Its widened intervals do not cover prior exploratory selection or imperfect cluster approximations.

## Reproduction

Use Python 3.11 and an LF checkout. The checks and arithmetic require only the standard library. Rendering uses Matplotlib with DejaVu Sans.

```sh
python -B partner_bias22.py
python -B partner_figure22.py --out /path/to/new/figure
```

The first command verifies the source manifest, ten earlier tables, all derived values and the packaged assets. To regenerate the three tables in a fresh location, add `--write /path/to/new/tables`. No private data are needed.
