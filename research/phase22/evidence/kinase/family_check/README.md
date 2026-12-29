# Kinase families improve the ranking of likely targets

The strongest exploratory PKIS1 approach reaches **.421657 MAP@10**, above PPB4 maximum by .008097 [−.061503, .076602] and below PPB3 mean by .178147 [.073649, .280433]. AIGIS gives a correct first choice on 74 of 123 positive queries. PPB3 does so on 73, a one-compound difference with an interval spanning zero. The six-study model is a separate choice. The two models remain research configurations.

## Same molecules, same kinase panel

Score all 424 receptors on 947 molecules. Use the inherited study and compound-group exclusions in each of four folds. Restrict the issued scores to 364 common addresses at grading. Count measured inhibition above 65 percent as active under this protocol. PKIS1 uses 184 molecules, 123 positive. The six studies have 744 positive compounds in total. Average the six within-study estimates with equal weight. Comparator training histories differ. The 4,096-draw chemical-group bootstrap excludes model selection.

| Model | PKIS1 MAP | Hit@1 | Recall@10 | AUROC | Six-study MAP |
|---|---:|---:|---:|---:|---:|
| PPB3 mean | .599805 | .593496 | .849778 | .971495 | .235644 |
| PPB4 active maximum | .413560 | .487805 | .628265 | .870956 | .186347 |
| Earlier tournament | .411946 | .585366 | .563279 | .872642 | .294478 |
| Specified partial correlation | .410202 | .577236 | .560927 | .872921 | .297765 |
| Protein similarity | .418445 | .585366 | .563724 | .872662 | .295918 |
| Family | .421024 | .577236 | .562000 | .873309 | .297721 |
| Family across widths | .421306 | .593496 | .567097 | .874629 | .298010 |
| Family with conditional fallback | .421657 | .601626 | .563839 | .872804 | .299309 |
| Add both signals | .416713 | .577236 | .557803 | .870749 | .303057 |

The [specified conditional score](../conditional/scores.tsv) loses .001745 [−.007944, .004440] against the earlier tournament on PKIS1. Its six-study change is +.003287 [.000506, .006725]. This first experiment also explored 110 adjustments in total. The biological comparison emerged from these variants.

## Which relationships matter?

The winning protein-similarity variant of the first study averages messages from the top four predicted targets, excluding the receiving receptor from its own evidence. This is a within-molecule operation. It uses an existing tournament that includes library information. In [254 paired reassignments](../reassignment/controls.tsv), 0 of 127 global permutations and 2 of 127 within-family permutations achieve the observed PKIS1 score. The corresponding six-study counts are 6 and 50. Replacing the continuous relationships with membership of the same family produces a larger PKIS1 point estimate.

A follow-up tested that family score against [510 new assignments](controls.tsv). There are 106 families on 424 addresses. Reassigning protein identity while fixing each receptor's family size preserves its number of neighbours. This changes 293–299 neighbour sets in each draw. The other addresses can remain fixed, including large unique families.

| Family policy or control | PKIS1 MAP | Draws at least as high as aligned | Six-study MAP | Draws at least as high |
|---|---:|---:|---:|---:|
| Aligned | .421024 | — | .297721 | — |
| Random reassignment, mean | .409523 | 1/255 | .293703 | 0/255 |
| Fixed degrees, mean | .410737 | 4/255 | .294313 | 2/255 |

These are conditional checks of the selected mechanism. Receptor exchangeability is uncertain. The comparisons do not measure the total biological contribution to AIGIS. Aligned family voting adds .009077 [.001493, .017782] to the earlier tournament on PKIS1 and .003243 [.000460, .006151] across six studies. The split-support rule uses the family message when positive and half of the conditional correction otherwise. It improves PKIS1 by .009711 [.002040, .017616] over the tournament but only .000634 [−.004454, .006256] over family voting. A full sum improves six-study MAP by .008579 [.002933, .015325] over the tournament, .067413 [.042807, .092333] over PPB3 and .116710 [.094538, .139771] over PPB4.

## What remains difficult

For the 50 PKIS1 molecules with two to four actives, split support reaches .5084 against PPB4's .3896. With five or more actives it reaches .2557 against .3816 across 44 molecules. PPB3 reaches .6311 and .5156 respectively. Improving leadership does not resolve broad-profile recall. Use the simpler family score, the split rule and the full sum as three frozen candidates for a fresh panel.

[Scores](scores.tsv) · [Paired estimates](paired.tsv) · [Breadth](strata.tsv) · [Source hashes](receipt.json) · [Updated competitive record](../../register/LATEST.md)

## Reproduction

See the [kinase driver](../../../studies/kinase/README.md) and [earlier tournament](../elite/README.md). The first study reads its stored scores. Each following script verifies the preceding private outputs. The initial worker exited before issuing scores. Its replacement processes training partitions serially. Only the successful, authenticated run contributes. The two historical scorers are the same extracted public versions as in the earlier tournament. Their original file hashes remain in the private-run recipes.

1. [Conditional plan](../../../studies/kinase/CONDITIONAL.md) and [recipe](../../../studies/kinase/conditional.json) run `conditional22.py kPartialB`.
2. [Protein control](../../../studies/kinase/REASSIGN.md) and [recipe](../../../studies/kinase/reassignment.json) run `reassign22.py kReassignA`.
3. [Family control](../../../studies/kinase/FAMILY.md) and [recipe](../../../studies/kinase/family_check.json) run `familycheck22.py kFamilyA`.

Use fresh output locations with restored authorised inputs. The parent receipts cover specific issued arrays. A regenerated archive with changed metadata must be compared on its decoded arrays before issuing a new chain of custody. No assessment outside the open six-study panel is needed.
