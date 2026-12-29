# Receptor effects from two historical chemical encodings

A new historical model combined chiral fingerprints with pharmacophore triangles. After fitting the historical bank, evaluate on the same six kinase studies using the 364 common kinases and a strict inhibition cutoff above 65%. All 184 PKIS1 compounds enter the audit. MAP@10 uses 123 with a measured active target.

| PKIS1 estimate | MAP@10 | Hit@1 | Recall@10 | AUROC | Six-study MAP@10 |
|---|---:|---:|---:|---:|---:|
| PPB3 mean | .599805 | .593496 | .849778 | .971495 | .235644 |
| PPB4 maximum | .413560 | .487805 | .628265 | .870956 | .186347 |
| Previous receptor model | .391145 | .544715 | .567122 | .873553 | .290186 |
| Declared mixture | .397204 | .569106 | .563649 | .872128 | .288530 |
| Selected effect estimate | .402469 | .569106 | .553035 | .870234 | .290470 |
| Effect with reassigned geometry | .403202 | .560976 | .551614 | .870295 | .288090 |

Each new row adds the respective discriminant to the standardised receptor score with coefficient .20. The declared mixture combines estimated active propensity, pharmacological evidence and measurement propensity. Its change in MAP against an otherwise identical within-ligand geometry reassignment is +.003300 [−.001697, +.009204].

Among the aligned configurations, the effect estimate gives the highest PKIS1 MAP and the highest equal-study MAP in this experiment. It outperforms the previous receptor model on PKIS1 by +.011325 [−.001965, +.026257]. It places more actives first and retrieves fewer by ten. Its difference from the reassignment is −.000733 [−.005305, +.003249]. The score alone cannot substantiate a geometric advantage. The negative control is excluded from the competitive selection.

The selected estimate trails PPB3 by .197335 [gap .089902 to .302039] and PPB4 by .011091 [gap −.058627 to .081927]. The conditional 95% intervals use 4,096 shared exponential weights on chemical groups and omit selection effects. See the [exposure reconstruction](../README.md) for the limitations of these unequal training histories.

[Plan](../../../studies/shape/DISCRIMINANT.md) · [Recipes](../../../studies/shape/discriminants.json) · [All estimates](scores.tsv) · [Paired effects](paired.tsv) · [Subgroups](strata.tsv) · [Receipt](receipt.json)
