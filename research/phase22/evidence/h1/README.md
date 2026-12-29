# Historical temporal retrieval and pharmacology

The comparison here uses a shared vocabulary of 2,117 targets on 107,869 development molecules. Each AIGIS and PPB list contains ten distinct targets. The archived ConPLex lists cover only the 80,526 molecules with mapped actives. Missing lists contribute no evidence. These are historical predictions and development-selected rules with different training resources. The release service has a separate input contract and scorecard.

## What changed

Starting from the archived risk14 policy, pool votes and rank evidence from 22 predictions. For the conservative offer, an outsider needs at least four votes, a measured or stringent endorsement, a standardised sign minus dispersion of at least 0.85, at least 97% positive opinions and mean weak mass at most 0.05. At most one such offer can replace a resident, with the first four protected during this step. Evidence ordering can still change.

A second, separately controlled step uses target relationships. When a very tight family crowds the list and the consensus requirements hold, one representative can displace closely related targets. An isolated mutual nearest neighbour with no historical assay support can also replace its heavily assayed partner. This step can change the leader. The terms “certain” and “credible” are internal rule names. Neither is a calibrated probability. Drug identities, document IDs and endpoint outcomes are unavailable as admission features.

| Archived or experimental rule | Kd actives / 1,141 ↑ | Kd weak / 180 ↓ | Panel preference ↑ |
|---|---:|---:|---:|
| PPB3 mean | 438 | 38 | 0.341796 |
| PPB3 max | 422 | 35 | 0.341794 |
| PPB4 max | 495 | 52 | 0.333175 |
| ConPLex released | 40 | unavailable | 0.525999 |
| Historical risk14 | 608 | 50 | 0.370895 |
| Conservative offer only | 611 | 51 | 0.370895 |
| Conservative offer and relationship step | **622** | **30** | **0.810550** |
| More permissive offer and relationship step | 623 | 34 | 0.810550 |
| Relaxed response guard and relationship step | 631 | 45 | 0.827791 |

The paired gain over risk14 on 80,526 positive queries was +0.004683 MAP@10 (0.663051 to 0.667734, descriptive scaffold interval 0.002585 to 0.006780), +425 active first ranks and +93 reported interactions at ten. AP divides by all reported positives for the query. The 109,324 positive interactions include misses. Recall increased by 0.001566 with an interval crossing zero. The offer-only control reached 0.672100 MAP@10. The biological step helped Kd weak exclusion at a cost in aggregate AP relative to that control. On all endpoints combined, active retrieval fell from 0.852828 to 0.850247 and weak return fell from 0.413269 to 0.408265. These effects are specific to the operating point and endpoint.

## Where the preference gain comes from

The archived measure averages the active-versus-weak ordering fraction within each mixed drug, document and endpoint panel. A missing target ranks below all ten returned targets. A pair of misses earns half credit. Twenty-nine Kd panels from nine papers contributed 14,657 comparisons. The conservative combination returned only the active for 200, only the weak for one and both for seven, with five correctly ordered. There were 14,449 ties from joint misses. Pair weighting gives 0.506891 versus 0.504059 for ConPLex. Most improvement concerns selective retrieval, with little direct evidence about ordering two simultaneously retrieved targets.

The panel-weighted advantage over ConPLex was +0.284551. The nine-document sign-flip diagnostic gives a two-sided probability of 0.296875. All single-study omissions retained a numerical advantage. Of the 36 two-study omissions, 35 retained a lead. The two largest studies accounted for 21 panels. Removing them leaves eight panels, scoring 0.563244 versus 0.594246. Weighting each study equally reduces the original advantage to 0.069665. The five fewer weak returns than PPB3 max also have a document interval crossing zero, and equal study weighting reverses that comparison. ConPLex has only 167 of 180 weak-record predictions and cannot enter that comparison. Requiring the historical clean fingerprint flag preserved all Kd observations.

## Reproduction and interpretation

The [study source](../../studies/h1/) contains the issue routine, original readout and a second implementation that reconstructs mappings, comparator ranks, conflicts, signed panels, true positives and group uncertainty from frozen inputs. Both readouts agree. This is an independent calculation on the same previously inspected development outcomes. No independent evaluation was opened. The complete exploratory menu is retained in `issued_menu.tsv`. The table above uses `hybrid_certain_selective` for the conservative combination. No rule here was promoted to the release predictor.

- [Metric populations and missingness](metrics.tsv) and [paired comparisons](contrasts.tsv)
- [Complete retrieval scores](retrieval.tsv), [panel diagnostics](pair_audit.tsv) and [leave-two-study analysis](drop_two.tsv)
- [Input and source pins](receipt.json) and [full development menu](issued_menu.tsv)
