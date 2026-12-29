# Sensitivity to supplied library composition

The [analysis plan](../../../studies/joint/REPRESENTATIVE.md) named the protein alignment comparison and 12 new layouts with at most 96 distinct structure owners. Four further layouts at each of three other sizes test sensitivity. All layouts reuse the same 18,323 queries, frozen fits and measured labels. The four roles are separate libraries. Repeated allocations change who can vote. No held labels influence geometry, peer choice or the reliability estimate.

A replay of the old hash layout matched 47 prediction fields in each role. It is excluded from each mean below. [Input identities](layout.tsv) and [scores](metrics.tsv) are available for all 100 packets and 25 assembled layouts. Four roles make one layout. For a paired interval, first average changes within query over the stated layouts, then use the original grouping for uncertainty. The AP comparison covers 14,631 positive queries in 1,050 groups.

## What changed

| Grouping | Distinct owners per library | Ordinary Joint | Response and geometric agreement | Difference | Matched protein alignment |
|---|---:|---:|---:|---:|---:|
| Hash | 63–64 | .679161 | .686567 | +.007406 | +.002952 |
| Hash | 93–96 | .682590 | .689839 | +.007249 | +.003118 |
| Near a seed | 93–96 | .696366 | .700758 | +.004392 | +.003160 |
| Deliberately spread | 93–96 | .683524 | .690891 | +.007366 | +.002572 |
| Hash | 244–255 | .690781 | .697282 | +.006501 | +.002615 |
| Hash | 480–493 | .696451 | .702788 | +.006337 | +.001819 |

Each row averages four new allocations. The last column compares a **different pair of models** using the planned evidence rule. It is not a decomposition of the adjacent MAP difference.

**Protein alignment.** The prespecified contrast was +.002950 [−.000021, +.005921]. It was positive in 12 of 12 allocations and 3 of 4 [roles](roles.tsv). The smallest and largest layout effects were +.002278 and +.004414. The alignment difference with the ordinary operator was +.002579. Their interaction was +.000371 [−.000082, +.000824]. Thus changing who shares a library is a stronger lead than the small change in voting formula. Alignment increased the number of actives by 106.2 and weak interactions by 123.0 per layout at ten, averaged over all queries. The independent alignment effect was larger at +.004373. On the whole-role arrangement the earlier ordinary contrast was −.000452. The positive difference on small libraries does not imply a general improvement on whole cohorts.

**Assay evidence.** With the evidence rule, the aligned assay model gained +.003563 [+.000134, +.006992] over the assay-only alternative. The stricter contrast with reassignment gave +.003565 [−.001137, +.008267]. Both were positive in all 12 primary layouts. Their reference models differ.

**Response-aware exchange.** On the same 12 layouts the comparison with ordinary Joint was +.006336 [+.003976, +.008695], with 126.3 more active and 58.0 fewer weak entries at ten per layout. The active count rose in all 24 new layouts and the weak count declined in 23. The geometric step alone gave +.000618 [−.000584, +.001821] on top of the response signal with conflict protection. The full response-aware method gained +.018795 [+.007090, +.030500] relative to its own Independent model (.675034), with 256.8 additional actives and 128.8 additional weak entries per primary layout. The direction of the weak-count comparison depends on the chosen baseline.

[Individual allocations](individual.tsv) and [paired intervals](paired.tsv) include all policies, operating points and subgroup counts for this analysis. These results test the sensitivity of a selected development approach to library composition. They do not provide independent validation or 24 independent replications of a biological effect.
