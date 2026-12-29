# Rank kinase targets by pairwise preference

Fit two complementary questions on previously inspected development studies. Which receptor exceeds 65% inhibition when the other does not? Which has the higher response when they differ by at least eight percentage points? Compare two directions of each pair and average against 12 fixed score-selected opponents. The study used 80 models across four held study partitions, five evidence settings, two objectives and two seeds. All 424 addresses receive scores before applying the 364-kinase common mask. PKIS1 has 184 compounds, 123 with at least one common active target.

| Method | PKIS1 MAP@10 | Hit@1 | Recall@10 | AUROC | Equal-study MAP@10 |
|---|---:|---:|---:|---:|---:|
| PPB3 mean | .599805 | .593496 | .849778 | .971495 | .235644 |
| PPB4 maximum | .413560 | .487805 | .628265 | .870956 | .186347 |
| Prior receptor specialist | .391145 | .544715 | .567122 | .873553 | .290186 |
| Declared light adjustment | .394389 | .560976 | .574147 | .875460 | .292824 |
| Selected three-view ensemble | .408723 | .577236 | .565134 | .872144 | .292648 |
| Selected quantitative preference | .396116 | .569106 | .554045 | .875718 | .296083 |

## What changed

The declared adjustment improved PKIS1 MAP by +.00324 [−.00711, +.01245]. Its equal-study advantage over the reassigned chemical geometry was +.00149 [+.00034, +.00324]. Versus the rewired receptor relation the change was −.00013 [−.00063, +.00010]. These controls affect distinct inputs. The stronger structural claim is not supported.

The three-view ensemble (`pool_joint`) adds the historical effect estimate and averages the adjusted nested, aligned and projected preference scores. Here the internal suffix describes the score combination. This is an individual-compound estimate and uses no peer library. Its PKIS1 improvement over the previous receptor specialist was +.017579 [+.002930, +.036172]. The remaining differences from PPB4 and PPB3 are −.004837 [−.076223, +.064276] and −.191081 [−.296064, −.084453]. The ensemble improves early ranking but has slightly lower recall than the previous specialist.

Giving greater weight to quantitative ordering (`aligned__order__strong`) led the six-study average. The equal-study advantage was +.005897 [+.000039, +.012397] over the prior specialist, +.060439 [+.036620, +.084937] over PPB3 and +.109735 [+.087730, +.132834] over PPB4. This differs from winning on every study. Published competitors have different [training histories](../README.md).

Intervals are nominal paired 95% ranges from 4,096 shared chemical-group reweightings. They condition on the chosen scores. The same data informed model selection. No reserved kinase evaluation entered these comparisons.

[Design](../../../studies/kinase/DUEL.md) · [Recipes](../../../studies/kinase/duel.json) · [All methods](scores.tsv) · [Differences](paired.tsv) · [Subgroups](strata.tsv) · [Signatures](receipt.json)
