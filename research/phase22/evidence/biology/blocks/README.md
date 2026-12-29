# Does receptor identity still matter within a family?

We kept the chemical input, omitted-role training procedure and 24 molecular neighbours fixed. We then reassigned protein information within measured-support bands, and in a second experiment within the intersection of family and support. Each intervention moved the protein evidence before refitting. This probes the value of assigning the right evidence to a receptor beyond coarse group membership. The [matched omission](../README.md) addresses the separate question of adding protein evidence in the first place.

## Primary readout

The 18,323 later development queries include 14,631 with at least one measured active. MAP@10 is averaged over those positives. For each cell we compare the aligned model with the mean across 32 refitted reassignments. Joint Prediction uses the same chemical contacts in both arms. The two graphs share assignments. The experiment used 520 fits, from two original plus 128 perturbed configurations across four omitted roles.

| Protein mixture | Prediction | Aligned | Support control | Family and support control | Gain over family and support, 95% interval |
|---|---|---:|---:|---:|---:|
| Functional | Independent | .641837 | .629028 | .630893 | +.010944 [.003745, .018144] |
| Functional | Joint | .695612 | .676163 | .678046 | +.017566 [.006064, .029067] |
| Extended | Independent | .641824 | .628302 | .630442 | +.011382 [.004451, .018313] |
| Extended | Joint | .690700 | .675691 | .678020 | +.012680 [.003903, .021458] |

No reassignment reached its corresponding aligned MAP in any of the eight contrasts. Chance fixed points ranged from 1 to 10 of 2,117 receptors with support stratification alone and 37 to 60 with both constraints. A corrected empirical tail fraction has resolution 1/33 per contrast. The contrasts share outcomes and models. This is an exploratory specificity test on the same development bank used to select the two mixtures.

## Where the gain comes from

Functional evidence in Joint Prediction recovered 14,485 active pairs, about 561 above the family-and-support control. It also returned about 416 more measured weak pairs in the ten. At rank one the direction was favourable for both measurements, with about 231 more actives and 73 fewer weak pairs. Both rank-one intervals include zero. On queries with both signs, preference rose from .762411 to .798271, a change of .035860 [.001313, .070408]. The extended graph gave a smaller gain in MAP and no detectable improvement in this preference measure. Functional evidence is the stronger lead for combining recovery and ordering. Excluding weak interactions from all ten remains a separate problem.

[Paired effects](effects.tsv) use a group sandwich interval with a two-sided t multiplier, conditional on the 32 assignments. Counts in the aligned and control columns are totals. For count metrics the mean and interval columns use per-query differences. Positive values favour alignment, so fewer weak returns count as an improvement. [Scores](scores.tsv) contain the individual assignments and role results. [Protocol](../../../studies/biology/ASSIGNMENT.md) · [Run recipes](../../../studies/biology/blocks.json) · [Model, order and assignment digests](receipt.json)
