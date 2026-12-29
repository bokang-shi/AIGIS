# F5 • Does adding Komet improve the AIGIS correction?

**The main Komet-assisted combination recovered 65 additional reports at its chosen threshold and used 76 more calls. The equal-budget gain was five reports, with substantial uncertainty.** This experiment asks whether Komet adds information after a matched AIGIS correction. A combined result does not count as a separate AIGIS-only win against Komet.

[Method and replay](../../../../studies/komet/ASSISTED.md) · [All 32 rules](public/summary.tsv) · [Paired differences](public/paired.tsv) · [Crossed intervals](intervals/crossed.tsv) · [90 calibration diagnostics](public/cells.tsv)

## A fair comparison of extra information

The previously reviewed F5 development panel contains 2,578 reports and 2,762 sampled non-reports from 436 held protein sequences and 2,882 molecular connectivity groups. The experimental corrections hold the AIGIS offset fixed. Every learned arm uses the same calibration samples, receptor omissions, residual learner and starts. The 58-column arms match one another in width. The 86-column arms also match one another. The additional external forecasts cost more than an AIGIS-only evaluation.

| B correction | Evidence | Reports / calls | Precision | Recall | MCC | AP | Reports at 1,629 |
|---|---|---:|---:|---:|---:|---:|---:|
| Replica | 58 AIGIS-only, repeated block | 1,752 / 1,845 | .949593 | .679597 | .678756 | .930520 | 1,566 |
| Dual | 58, Komet replaces repeated block | 1,817 / 1,921 | .945862 | .704810 | .694652 | .931335 | 1,571 |
| Self | 86 AIGIS-only | 1,820 / 1,930 | .943005 | .705974 | .692896 | .931137 | 1,571 |
| Support | 86, Komet and paired support | 1,919 / 2,058 | .932459 | .744375 | .712610 | .931666 | 1,569 |
| Rotated | 86, permuted support correspondence | 1,918 / 2,058 | .931973 | .743988 | .711840 | .931834 | 1,574 |

The common threshold policy maximises each score’s validation Matthews correlation coefficient (MCC), accepting entire ties. With the selected thresholds held fixed, Dual minus Replica gave +.02521 recall [.00701, .05059] and −.00373 precision [−.01119, .00105]. At exactly 1,629 calls, the gain was +5 [−6.86, 12.95] reports. Re-estimating thresholds within draws widened the recall interval to [−.07723, .09147]. Average precision (AP) changed by +.000815 [−.001160, .002791]. In assignment A, Dual gained +.00737 recall [−.00281, .01828] over Replica.

For the wider arms, Support minus Self recovered 99 additional reports but lowered precision by .01055. It lost two reports [−8.73, 12.83] at the fixed 1,629 calls. Comparing Support with Rotated isolates whether the correct correspondence matters. The small recall change of +.00039 [−.00591, .00655] and AP change of −.000169 [−.001024, .000686] give little evidence that it does.

## Implications for a screen

At the threshold covering the strongest 30% of validation predictions, Dual retained 1,335 assessment pairs and recovered 1,318 reports. Replica retained 1,325 and recovered 1,306. These are changing realised workloads. Both selected only reported pairs at the narrower 10% validation coverage level, on 532 and 522 assessment calls respectively. Perfect empirical precision in a retained subset cannot establish biochemical selectivity. The outcomes are recorded reports versus sampled non-reports.

The 4,096 crossed resamples use molecular connectivity and protein sequence. Rank effects use paired influence contributions with both grouping axes. Intervals are nominal and omit the broader policy search. The evidence supports retaining the AIGIS-only correction as the simpler development reference. Experiments combining Komet may be useful when a different operating point is wanted. They have not established stronger overall ranking or a clear improvement at the same workload.

[Positive coverage](public/positive_coverage.tsv) · [Abstention and retained decisions](public/selective_coverage.tsv) · [Matched source comparisons](../matched/README.md) · [Aggregate hashes](manifest.json)
