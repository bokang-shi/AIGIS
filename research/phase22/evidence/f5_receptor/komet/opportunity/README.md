# Keeping unfamiliar molecules in the call list

Reciprocal Support recovered **27 additional reports for unfamiliar molecules at the same total yield** in the reviewed BioSNAP development panel. Imposing a minimum of 52 calls among the 172 pairs with a molecular connectivity missing from training moved 30 calls. The displaced and newly selected sets each contained 27 reports. This is a retrospective screen design. It leaves each trained model and its separate validation-MCC operating point unchanged.

## Allocating 1,629 calls over 5,340 held-protein pairs

Each row applies one eligibility definition at a time. The minimum is the protected group’s proportional share of the budget, rounded once. Fractions below show reports per call in the group. Every predictor was subject to the same floor.

| Eligible pairs | Group size, reports | Support before | Support with floor | Tail with floor | Historical Komet with floor | All reports with floor, Support vs Komet |
|---|---:|---:|---:|---:|---:|---:|
| Connectivity absent from training | 172, 93 | 21/22 | 48/52 | 49/52 | 41/52 | 1,580 vs 1,540 |
| Connectivity absent from training and validation | 99, 60 | 16/16 | 30/30 | 30/30 | 28/30 | 1,581 vs 1,542 |
| Exact SMILES absent from training | 180, 98 | 21/22 | 51/55 | 52/55 | 43/55 | 1,581 vs 1,540 |
| Maximum similarity below .50 | 84, 43 | 9/10 | 23/26 | 23/26 | 20/26 | 1,580 vs 1,543 |
| Maximum similarity below .40 | 55, 30 | 4/5 | 15/17 | 16/17 | 15/17 | 1,580 vs 1,545 |

The primary 172-pair group includes 99 molecular connectivities and 109 protein sequences. In 4,096 paired crossed resamples, Support’s own increase of 27 group reports had a nominal 95% interval of +6.22 to +46.58. The total change of zero had an interval from −12.78 to +10.58. This cannot establish equivalence. Relative to Komet with the same minimum, the gain of seven group reports had an interval from −10.57 to +13.04 while the total gain of 40 was +2.97 to +121.27. A group advantage alone is uncertain.

With 1,842 calls, proportional protection increased Support’s group reports from 30 to 53 and the total from 1,753 to 1,758. With 2,338 calls, the changes were 54 to 62 and 2,084 to 2,086. Raising the minimum to 1.5 times the proportional fraction at those three budgets cost 7, 3 and 5 total reports respectively, against the corresponding unrestricted Support lists. A more aggressive policy imposes a measurable trade-off.

## Interpretation and verification

Each query protein is absent from training and validation. Most molecular connectivities are familiar. The similarity calculation compares radius-two, 2,048-bit Morgan fingerprints against the 4,383 training molecules. The 455,832 direct Tanimoto comparisons for 104 unseen exact SMILES agreed with the archived similarities to within 2.95 × 10⁻⁸. Missing a connectivity and having no close training analogue are different conditions. The subgroups overlap and must not be added.

This panel and the previous models were already examined. Counts describe reported interactions versus sampled unreported pairs. Larger protected-group yields do not establish novel bioactivity, causal improvement or performance on a new panel. The order under a budget depends on the group composition. For pointwise predictions use the separately reported thresholds.

[Complete decisions](allocations.tsv) · [Paired intervals](paired.tsv) · [Replay](../../../../studies/komet/OPPORTUNITY_REPLAY.md) · [Underlying reciprocal comparisons](../reciprocal/README.md)
