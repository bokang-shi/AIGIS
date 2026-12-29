# Rerunning historical H on omitted development roles

The [technical record](historical-roles.json) measures a raw reconstruction after development selection. The comparison uses the historical 2,117 eligible proteins on a 2,637-position index. The [historical launcher](historical-acquisition.md) for new inputs uses a separate full-availability encoder and donor bank. The values below do not describe that service or an independent validation.

The reconstruction covers roles 0, 1, 2, 3. There are **18,323 eligible queries** in 1,322 chemical groups. This includes 14,631 with at least one measured active target and 6,119 with both active and weak measurements. The corresponding active and weak pair counts are 18,125 and 13,099. One identity-vetoed query is excluded from the later development evaluation and all votes. The witness archive retains its original 18,324 rows.

Each role supplied a separate library. The role-specific historical models and witnesses can use the other roles. The vetoed query can therefore appear in training history when its role is available. Chemical group and fingerprint checks apply to the recorded historical witness bank. Earlier population-selected calibration remains a limitation. Orders were sealed before the outcome reader ran.

## Independent Prediction and Joint Prediction

MAP@10 divides each precision sum by **all** active labels, including those beyond ten. Hit@1 and macro Recall@10 use the same positive-query denominator. Active and weak counts use every eligible query. Preference averages the fraction of measured active–weak pairs with the active ranked higher, per mixed query. Both targets absent from ten count as a tied pair. Weak counts should decrease.

| Procedure | MAP@10 | Hit@1 | Recall@10 | Preference | Active first | Weak first | Active at ten | Weak at ten |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent kernel | 0.671951 | 0.622514 | 0.796396 | 0.778853 | 9,108 | 1,370 | 14,199 | 6,687 |
| Independent Agreement | 0.675034 | 0.628528 | 0.796601 | 0.783382 | 9,196 | 1,339 | 14,212 | 6,655 |
| Independent H base | 0.764261 | 0.729820 | 0.863666 | 0.863345 | 10,678 | 1,439 | 15,396 | 7,563 |
| Independent archive | 0.770917 | 0.737817 | 0.866360 | 0.869118 | 10,795 | 1,436 | 15,454 | 7,440 |
| Independent H specialist | 0.770857 | 0.737749 | 0.866155 | 0.869015 | 10,794 | 1,435 | 15,451 | 7,445 |
| Joint kernel | 0.710858 | 0.666462 | 0.825778 | 0.796948 | 9,751 | 1,577 | 14,687 | 7,109 |
| Joint Agreement | 0.716624 | 0.673775 | 0.828275 | 0.798615 | 9,858 | 1,522 | 14,748 | 7,014 |
| Joint H base | 0.813345 | 0.791675 | 0.888977 | 0.886839 | 11,583 | 1,631 | 15,922 | 8,206 |
| Joint H specialist, 12 | 0.826008 | 0.805413 | 0.898933 | 0.904026 | 11,784 | 1,631 | 16,100 | 8,045 |
| Joint archive, 22 | 0.826534 | 0.805755 | 0.899400 | 0.904782 | 11,789 | 1,623 | 16,108 | 8,046 |
| Joint H specialist, 22 | 0.826475 | 0.805618 | 0.899503 | 0.905061 | 11,787 | 1,631 | 16,109 | 8,045 |

The two H bases are the related-tail Independent order and the adaptive Joint order. The specialists apply first-place admission, a signed lower-rank rule using molecular offers and a historical companion rule. The Joint versions differ only in the optional first-place neighbourhood. The adaptive vote retains its original 12-owner graph in both versions. The 22-owner challenger uses a chiral atom-pair graph. The archive rows use the corresponding earlier specialist outputs. Kernel and Agreement use matched existing role-specific orders.

## Paired differences

Every row subtracts the listed reference from the reconstructed specialist on the same queries. The Joint comparisons use the 22-owner challenger. The brackets are nominal 95% intervals from chemical-group clustered standard errors. Repeated inspection and model selection remain outside these intervals. The final column excludes the chemical group used for the separate influence check, labelled 7 in the development bank.

| Reference | Δ MAP@10 [95% interval] | Δ active first | Δ weak first | Δ active at ten | Δ weak at ten | Δ preference | Δ MAP outside group 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent archive | -0.000060 [-0.000323, +0.000204] | -1 | -1 | -3 | +5 | -0.000103 | -0.000061 |
| Independent kernel | +0.098906 [+0.044308, +0.153504] | +1,686 | +65 | +1,252 | +758 | +0.090162 | +0.094266 |
| Independent Agreement | +0.095823 [+0.041747, +0.149899] | +1,598 | +96 | +1,239 | +790 | +0.085633 | +0.091450 |
| Independent H base | +0.006596 [-0.003871, +0.017064] | +116 | -4 | +55 | -118 | +0.005671 | +0.001269 |
| Joint archive | -0.000059 [-0.000335, +0.000217] | -2 | +8 | +1 | -1 | +0.000279 | -0.000064 |
| Joint kernel | +0.115617 [+0.050483, +0.180751] | +2,036 | +54 | +1,422 | +936 | +0.108113 | +0.105438 |
| Joint Agreement | +0.109851 [+0.045478, +0.174224] | +1,929 | +109 | +1,361 | +1,031 | +0.106446 | +0.099786 |

## Where the forecasts differ

The table gives separate development slices. Chemical similarity uses the stored later-benchmark similarity field. Intermediate means at least 0.50 and below 0.70. Active-count strata overlap with the chemistry and role strata. These comparisons are descriptive.

| Slice | Rows | Positive | Kernel | Agreement | H | Joint kernel | Joint Agreement | Joint H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Role 0 | 4,581 | 3,699 | 0.742277 | 0.745320 | 0.777443 | 0.765943 | 0.772359 | 0.797756 |
| Role 1 | 4,582 | 3,698 | 0.573810 | 0.573443 | 0.770323 | 0.603730 | 0.606608 | 0.865802 |
| Role 2 | 4,580 | 3,570 | 0.685262 | 0.690237 | 0.789024 | 0.722145 | 0.735381 | 0.850032 |
| Role 3 | 4,580 | 3,664 | 0.687037 | 0.691798 | 0.747047 | 0.752374 | 0.753119 | 0.792823 |
| Group 7 | 222 | 222 | 0.029409 | 0.049820 | 0.429476 | 0.006761 | 0.019875 | 0.783003 |
| Outside group 7 | 18,101 | 14,409 | 0.681851 | 0.684667 | 0.776117 | 0.721707 | 0.727359 | 0.827145 |
| Similarity below 0.50 | 8,098 | 6,688 | 0.513506 | 0.518854 | 0.685571 | 0.582980 | 0.589624 | 0.794334 |
| Intermediate | 7,287 | 5,700 | 0.786614 | 0.787744 | 0.831134 | 0.805571 | 0.810262 | 0.847046 |
| Similarity at least 0.70 | 2,938 | 2,243 | 0.853006 | 0.854298 | 0.871980 | 0.851470 | 0.857348 | 0.870035 |
| One active | 12,353 | 12,353 | 0.682380 | 0.684641 | 0.784843 | 0.724824 | 0.729898 | 0.841040 |
| Multiple actives | 2,278 | 2,278 | 0.615396 | 0.622938 | 0.695014 | 0.635125 | 0.644646 | 0.747493 |
| At least five actives | 64 | 64 | 0.685451 | 0.702491 | 0.706775 | 0.704853 | 0.714497 | 0.742732 |
| Active and weak | 6,119 | 6,119 | 0.620130 | 0.626011 | 0.800791 | 0.662676 | 0.669068 | 0.887153 |

## What remains recoverable

For each method, keep the returned ten and place its known actives first to measure the ordering gap. Add the active targets recoverable from the union of its 72-slot molecular offers and its actual ten to measure admission loss. Further active targets require new supply. A final term accounts for the ten-position capacity. These are oracle decompositions using labels after prediction. They are not attainable model estimates.

| Specialist | MAP@10 | Ordering gap | Admission gap | Supply gap | Capacity gap | Missed in union | Missed outside union |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent H | 0.770857 | 0.095298 | 0.062136 | 0.071697 | 0.000011 | 1,310 | 1,362 |
| Joint H | 0.826475 | 0.073028 | 0.040349 | 0.060137 | 0.000011 | 888 | 1,126 |

## Reconstruction audit

Across aligned query and target identities, the two reconstructions shared 1,291,709 valid molecular offers. There were 521 earlier-only and 524 reconstructed-only offers. The proposal set changed for 414 queries. The [atom traversal discrepancy](historical-acquisition.md#keep-atom-traversal-reproducible) affected 8 rows, of which 8 changed offer membership. Equal proposal membership cannot guarantee equal calibrated margins or ranks.

| Role | Encoder | Eligible | Other-role witnesses | Joint owners | Changed offer sets | Changed Independent tens | Changed Joint tens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Windows RTX 5080 Laptop GPU | 4,581 | 13,742 | 4,429 | 214 | 517 | 1,102 |
| 1 | Windows RTX 5080 Laptop GPU | 4,582 | 13,742 | 4,432 | 59 | 427 | 862 |
| 2 | Windows RTX 5080 Laptop GPU | 4,580 | 13,744 | 4,321 | 58 | 357 | 882 |
| 3 | Windows RTX 5080 Laptop GPU | 4,580 | 13,744 | 4,396 | 83 | 311 | 831 |

**Independent Prediction.** Relative to the archive, 53 first choices, 772 unordered top-ten sets and 1,612 ordered lists changed. Of those changed lists, 1,435 had unchanged molecular offer sets.

**Joint Prediction.** Relative to the archive, 40 first choices, 1,478 unordered top-ten sets and 3,677 ordered lists changed. Of those changed lists, 3,509 had unchanged molecular offer sets.

The ordinary neighbour membership differed on 0 rows. The 22-owner challenger had 0 different ordered neighbourhoods. The [record](historical-roles.json) includes role-specific source and forecast digests, the two graph comparisons, per-method metrics and paired subgroup counts. No candidate rows, assay outcomes or private model data are distributed.

## Choice of encoder environment

At 14:29 UTC on 29 December 2026, before the new role-two library was assembled or graded, the campaign recorded a choice of 29 Windows GPU blocks for role two. Twelve were complete then. The plan allowed a different complete environment only if coverage or the deadline required it. All four roles used the Windows RTX 5080 Laptop GPU requests. No switch was needed. The CPU forest and library calculations ran separately on Linux. The [backend audit](historical-backends.md) uses separately paired requests. It contributes no rows to the primary forecast. This timestamp records the host decision only. The prediction rules had already been explored on development data.

The private assembly record has SHA-256 `17327c510544d49cb2bcc0c31dd8827b0b70b25c42db78e31993a09e7097bf8f`. Its role-two decision section alone has SHA-256 `1b50662d6235619538c643e12ef2a291d0b7e9c2c64c4564f8f704a2c5353dcd`.

The metric summary counts 1,322 chemical groups across all eligible queries. The candidate ceiling reports 1,050 groups containing at least one positive query. Its group field therefore has a narrower denominator. For subsequent proposals without changing the first three positions, see the [community comparison](historical-community.md).
