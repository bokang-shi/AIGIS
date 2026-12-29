# Does sharing kinase representations across assay endpoints improve selectivity?

The shared-receptor model did not improve on the ordinary historical choice rule. Use the earlier [six-screen results](../h6/README.md) for the competitive record. This experiment tests how the 63,118 historical ligands with comparisons can transfer to a later choice. It covers 2,644,833 historical same-endpoint observations, then issues all 84,842 requests before grading 84,578 eligible comparisons. There are 162,821 paired reversals. The three columns have different meanings and use the original six-screen weights.

| Variant | One ligand, choose correctly | Order opposite preferences | Both choices correct |
|---|---:|---:|---:|
| Ordinary historical score | .808551 | .831946 | .559227 |
| PPB3 mean | .814402 | .840202 | .515302 |
| PPB4 active maximum | .817919 | .823141 | .505457 |
| Shared utility | .799695 | .832478 | .549210 |
| Shared interaction | .801135 | .830844 | .554846 |
| Primary shared reversal | .801206 | .830254 | .552929 |
| Reassign within pairs | .798227 | .829754 | .548174 |
| Omit one representation | .794222 | .828660 | .546812 |

The registered reversal variant changed choice by −.007346 [−.014100, −.000592], ordering by −.001692 [−.006614, .003230] and both-correct recovery by −.006297 [−.015438, .002843] relative to ordinary. Against reassignment its three changes were positive with all intervals spanning zero. The 132 non-reference configurations share both models and outcomes. The best non-shuffled choice variant scored .807455. A smaller exposure correction scored .838876 for ordering and .570323 for both choices. All three are behind the previous leaders.

[Aggregate scores](summary.tsv) · [Study-specific scores](arms.tsv) · [Intervals](paired.tsv) · [Exposure dependence](bins.tsv) · [Receipt](receipt.json)

## Reproduction

The [protocol](../../studies/choice/CROSSASSAY.md) fixes the common and endpoint-specific receptor channels. The reader reopens only the previously approved six development screens. The three historical encoders are frozen. Six variants each train under three seeds, with 1,500 updates per seed and a stored final state. All predictions are checked under interchange of the two receptors. Labelled controls come from the separate reader. The six historical contrasts are correlated and the external training histories differ.

In the [private study environment](../../studies/choice/README.md) use the forecast and history inputs in [the manifest](../../studies/choice/crossassay.json). Run `python crossassay22.py hCrossAssay` with a fresh output directory and 20 CPU threads. The job completes the six variants before aggregating the saved states and running the reader. Use the same historical classification, request and opposition receipts as in the earlier study. Regeneration in a new output location changes file provenance. Retain the original generated forecasts privately.
