# Two free conformations on six kinase studies

The common mask covers 364 receptors from a fixed 424-column forecast. Each model submits all receptor scores before masking. The primary triangle-mean residual uses the same modest weight as on the [separate H6 preference comparison](../../h6_geometry/triangles/README.md). Reassignment preserves chemical site counts and precomputed positions.

| PKIS1 · 184 compounds, 123 with a positive | MAP@10 | Hit@1 | Recall@10 | AUROC |
|---|---:|---:|---:|---:|
| PPB3 mean | .599805 | .593496 | .849778 | .971495 |
| PPB4 active maximum | .413560 | .487805 | .628265 | .870956 |
| AIGIS receptor specialist | .391145 | .544715 | .567122 | .873553 |
| AIGIS with the specified triangle-mean residual | .394005 | .569106 | .570199 | .873134 |
| AIGIS with the selected directional and triangle residual | **.397815** | .577236 | .561545 | .873622 |

The primary aligned-minus-reassigned MAP difference was +.004350 [−.001521, +.010872] on PKIS1 and +.001044 [−.001058, +.002919] over equally weighted studies. Both remain uncertain.

The highest PKIS1 MAP among these AIGIS policies used a 60/40 mixture of directional and triangular views, added at .12 of the standardised receptor score scale. On the same 4,096 group resamples the selected policy improved MAP by +.006670 [+.001326, +.014479] over the receptor specialist and by +.007960 [+.000047, +.016166] over the reassignment. Selection used these data. The intervals do not adjust for this search. Earlier placement of hits comes at the cost of lower recall than the receptor specialist. Equal-study MAP was .292575 for that selection.

The gaps to PPB3 and PPB4 remain −.201990 [−.299108, −.098812] and −.015745 [−.077303, +.052860]. Different training histories and the [historical exposure analysis](../README.md) limit generalisation. These values describe the original common-panel development comparison. The other two kinase evaluations remain closed.

[Design](../../../studies/shape/TRIANGLES.md) · [Run record](../../../studies/shape/triangles.json) · [All scores](scores.tsv) · [Subgroups](strata.tsv) · [Paired differences](paired.tsv) · [Signatures](receipt.json)
