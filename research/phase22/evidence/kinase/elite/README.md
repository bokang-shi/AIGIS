# Direct competition among 48 kinase candidates

For each compound, the [earlier preference forecast](../preferences/README.md) nominated 48 of 424 kinases. The investigator compared every unordered pair of nominees in both directions, 1,128 contests per compound and model. This reuses 80 fitted models across the four study partitions. No receiver training, competitor score or measurement mask enters nomination or scoring. The [plan](../../../studies/kinase/ELITE.md) and the [run manifest](../../../studies/kinase/elite.json) describe the ablations.

| Forecast | PKIS1 MAP@10 | Hit@1 | Recall@10 | AUROC | Six-study MAP@10 |
|---|---:|---:|---:|---:|---:|
| PPB3 mean | .599805 | .593496 | .849778 | .971495 | .235644 |
| PPB4 maximum | .413560 | .487805 | .628265 | .870956 | .186347 |
| Previous ensemble | .408723 | .577236 | .565134 | .872144 | .292648 |
| Declared twelve-opponent correction | .408273 | .577236 | .553171 | .871031 | .293934 |
| Nested active gate plus twelve opponents | .411946 | .585366 | .563279 | .872642 | .294478 |
| Quantitative preference plus mean margin | .397079 | .577236 | .558179 | .874699 | .297780 |

PKIS1 contains 184 compounds and 123 positive panels over 364 shared addresses. A retrieved first target is more often active under the selected gate than under PPB4, but fewer of the known actives reach the first ten. The selected gate improves on the Phase XX receptor specialist by .020802 [+.005129, +.039071]. Differences from PPB4 and PPB3 are −.001614 [−.073063, +.067629] and −.187858 [−.291864, −.082593]. The declared correction alone slightly hurts. The stronger estimate depends on selecting a different underlying gate from 197 issued forecasts.

Giving each of six screens equal weight changes the comparison substantially. There are 947 study rows and 744 positive panels. Quantitative preference improves on PPB3 by .062136 [+.038845, +.086065] and PPB4 by .111433 [+.090045, +.134192]. Its difference from learned dynamic scoring is only .003836 [−.001754, +.009773]. The two selected policies answer different questions. These chemical-group intervals condition on the chosen policies. Study overlap, selection and unequal training histories prevent extrapolating these results to unfamiliar kinases.

Read the [scores](scores.tsv), [paired contrasts](paired.tsv), [subgroups](strata.tsv) and [receipt](receipt.json) together.
