# What does a hit on an unfamiliar receptor mean?

In the [rolling 2022–23 evaluation](../forward/README.md) each of 38,814 compounds had a separate slate of at most 96 unfamiliar receptors. There were 2,075 known active and 1,585 measured weak associations on unfamiliar receptors. The union of nominees covered just 265 of these actives across eight of 35 receptors. This ceiling applies to these particular nominees. It says nothing about the maximum achievable by another nomination method.

## Separate list

| Policy | Active at 1 | Active at 10 | Weak at 10 | Active at 32 | Expected at 32 |
|---|---:|---:|---:|---:|---:|
| Annual | 3 | 58 | 19 | 102 | 111.90 |
| Reciprocal | 3 | 61 | 18 | 104 | 112.59 |
| Receptor only | 1 | 19 | 4 | 256 | 254.81 |
| Declared target-conditional transfer | 8 | 37 | 17 | 64 | 70.22 |
| Prior ranks, compound transfer | 0 | 70 | 23 | 92 | 96.29 |
| Prior ranks, ranked blend | 23 | 70 | 18 | 96 | 111.71 |
| Compound cost adjustment | 11 | 23 | 9 | 252 | 232.03 |

The last column conditions on the year, how often a receptor can be returned and how often that policy selects it. Give each eligible compound the corresponding marginal selection probability and add over known actives. This expectation makes no claim about independence or the precision of unmeasured pairs. The receptor-only result at 32 almost exactly matches this expectation. One receptor contributes 228 of 256 hits.

The declared biological transfer policy trails its permuted control at ten, 37 versus 50. The selected ranked blend adds 21 and loses 12 versus the reciprocal policy. The change is +0.43 percentage points with a family interval of −1.48 to +2.34 points. All 23 first-position recoveries concern one receptor. At ten, removing its largest contributor leaves only eight hits. Selection over 80 policies remains exploratory.

## Competing for the same ten positions

The strongest recorded net recovery under a shared budget is four new actives and two fewer weak entries in 2,000 substitutions, all gains on one receptor. The change in average precision is +.00000985 [−.00000955, +.00002925]. A separate discovery slate is more informative here. Preserve the established ranking and invest in nomination breadth.

## Replay

The [plan](../../../studies/transfer/WITHIN.md), [recipes](../../../studies/transfer/within.json) and [receipt](receipt.json) link all 54 fits to [ranks](ranks.tsv), [paired comparisons](paired.tsv) and [substitutions](exchange.tsv). The 2023 fit resumed serially after a worker failure. It reused verified fits and the original code. The final grader masks empty addresses before computing annual indices and separates lookup keys from scorer names. Earlier incomplete grading attempts supply no results.
