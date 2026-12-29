# Does receptor-specific potency fitting improve on local averaging?

**Yes, for the two stand-alone forecasts.** The difference largely vanishes when each score contributes 30% to the same historical specialist. The existing response ensembles remain the stronger practical predictors.

| AUROC measure | Units | Local average | Regularised kernel | Paired difference and nominal 95% interval |
|---|---:|---:|---:|---:|
| Compounds per receptor, mixed | 351 | .599794 | .651633 | +.051838 [.025735, .077942] |
| Same, distinct scaffolds | 350 | .599363 | .651128 | +.051765 [.026164, .077365] |
| Targets per drug, mixed | 168 | .713647 | .779427 | +.065780 [.026763, .104797] |
| Compounds per receptor, mixed, 30% | 351 | .733312 | .735113 | +.001801 [−.004499, .008100] |
| Same, distinct scaffolds, 30% | 350 | .730556 | .730458 | −.000099 [−.005991, .005794] |
| Targets per drug, mixed, 30% | 168 | .835030 | .836505 | +.001476 [−.017039, .019990] |

The first comparison is the planned additive chemistry kernel on the [development panel](../README.md). The common response estimates use all 611,422 qualifying concentration records from 508,234 historical molecule–protein pairs. Of the 2,607 common receptors, 2,318 had qualifying measurements. The fit limits 161 large panels to 768 basis molecules, sampled without replacement, retaining all observations in the objective. The average uses all reference molecules. Unmeasured cells are never called inactive. A limited comparison can involve zero scores where training support is absent. Both methods use five exact chemical similarity views. The additive model uses their mean, the second arm averages squared similarities.

The [paired table](differences/paired.tsv) contains 272 dependent readouts. The `tree_` prefix is inherited from the original grader and denotes a direct kernel prediction here. The `screen_` prefix combines the same global-standardised forecast with a 70% contribution from the Phase XX paired specialist. Its earlier mixed within-protein AUROC was .736888. The additional kinase selectivity channels and receptor borrowing experiments are secondary. Neither kernel family replaced the selected response specialist. In particular the highest single Ki within-drug score in this comparison was .900083 against the earlier study's .913352. The leading reversal score of .822326, under receptor reassignment, did not improve on .843844.

[All methods and panels](absolute.tsv) · [DTA Atlas endpoint comparisons](atlas.tsv) · [Reversal results](rectangles.tsv) · [Paired reversal comparisons](opposite.tsv)

## Reproduction

See the [study plan](../../../studies/response/RIDGE.md), [code and input hashes](../../../studies/response/ridge.json) and [licensed environment](../../../studies/response/README.md). Run in the private study runtime with the original verified `amountA` and `frExactBank` buffers. The first program checks its historical similarity calculation against the separately stored query intersections. The two programs seal all four endpoint matrices before extracting the 9,837 common cells. The comparison stage checks every reported paired marginal against the full-panel summary. The study neither changes the production service nor opens an independent evaluation.

```sh
python ridge22.py frRidgeA 1
python ridge22.py frRidgeB 2
python bounded22.py ridgeG frRidgeA frRidgeB
python ridge_pair22.py ridgePairA frRidgeA frRidgeB ridgeG
```

The model is deterministic under its archived software and inputs. A retained forecast receipt identifies each original run. The full matrices are temporary and recoverable from those inputs. The checked cell forecasts and complete aggregate summaries are retained privately.
