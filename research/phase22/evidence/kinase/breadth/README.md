# Can a predicted activity count guide retrieval?

**Why try it.** On PKIS1, the [48-kinase tournament](../elite/README.md) ranked above PPB4 on compounds with one to four known active kinases. Its shortfall was concentrated on compounds with five or more. Those groups depend on the outcomes. The new predictor estimates breadth from the distribution of nested predictions across all 424 receptors. The 364-receptor common measurement mask enters only at grading.

| PKIS1 actives | Compounds | Tournament MAP@10 | PPB4 max | PPB3 mean | Learned gate |
|---|---:|---:|---:|---:|---:|
| One | 29 | .5279 | .5033 | .6736 | .5217 |
| Two to four | 50 | .4929 | .3896 | .6311 | .4850 |
| Five or more | 44 | .2436 | .3816 | .5156 | .2408 |
| Any | 123 | .411946 | .413560 | .599805 | .406313 |

The gate distinguished 44 broad compounds from the other 140 at AUROC .705682. Across all six studies the pooled value was .746476 on 947 compounds. Strong group discrimination did not identify when to replace the ordering. PKIS1 changed by −.005633 [−.014413, +.001347] versus the tournament. Giving each study equal weight, the change was +.000790 [−.000924, +.002460]. These are conditional chemical-group intervals over 4,096 bootstrap draws.

**Exploratory signals.** Letting the specialist help *less* when predicted breadth was high reached .298677 on the equal-study average. This beats PPB3 by .063033 [+.039174, +.087567] and PPB4 by .112329 [+.090556, +.134845]. A different policy, `smooth_entry_36`, returned an active first on 73 of 123 positive PKIS1 panels, tying PPB3 at .593496. Its MAP@10 was .409494. Selection was on the same development panels. For this screen retain the tournament as the MAP reference.

**Replay.** Three seeds × (two breadth models + four evidence variants × two response models) × four study partitions = 120 fits. A wrong post-save assertion stopped the first pass. The corrected program reloaded every model, regenerated all 120 prediction arrays and matched them element by element before scoring. The [manifest](../../../studies/kinase/breadth.json) distinguishes the two implementations. See the [protocol](../../../studies/kinase/BREADTH.md), [breadth estimates](breadth.tsv), [bands](bands.tsv), [full results](scores.tsv), [paired tests](paired.tsv) and [verification record](receipt.json).
