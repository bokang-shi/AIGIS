# Do high-coverage catalogue perturbations still matter at fixed exposure?

**BindingDB provides a conditional lead.** When we kept the historical exposure trend fixed and rotated the remaining catalogue features, the original features recovered .02997 more within-drug concordance in a catalogue-only model. The advantage shrank to .00823 with sequence present and the interval included zero. BioSNAP retained a smaller within-drug signal with sequence present. An ensemble of eight sequence-conditioned rotations even outranked a single unmodified catalogue-only model on BioSNAP. That result points to stabilization as a useful control.

[Methods and restore](../../../../studies/km_graph/exact/rotations/README.md) · [Fixed rules](../../../../studies/km_graph/exact/rotations/ROTATE.md) · [Prior real permutations](../README.md) · [Verification](manifest.json)

## Why this follow-up was needed

On the 14,928-record BindingDB panel the exact exposure-matched permutation in the parent study could change only 8.17% of movable training appearances. Binning exposure more coarsely lifted coverage to 78.26%. The second comparison showed a within-drug benefit, but it also relaxed the matching rule. The new controls change the amount of information moved while keeping several measures of training exposure exactly balanced. They are synthetic feature interventions and can produce implausible protein coordinates.

Each of 96 development intersections per panel uses the original disjoint-compound and disjoint-protein groups. The panels have 5,640 active and 9,288 weaker BindingDB measurements, and 5,001 reported and 4,765 sampled unreported BioSNAP pairs. The six allocations reuse records. No reserved analysis was opened. Each of 15,744 role-specific fits uses the exact historical pair model from the parent study. Receiving protein coordinates, roles and outcome conventions stay unchanged. The synthetic controls change the training catalogue and refit the model. Each role uses two aligned fits and eight draws for each of the five perturbations in both feature sets.

## What stays fixed?

Within each catalogue-availability and mapping pattern, rotate the historical receptor coordinates in planes orthogonal to the selected covariates. The main covariates are a constant, positive count, total count, log of one plus total count and a smoothed reported-positive fraction. Thus all class-weighted feature means across the source panel and the ordinary covariance stay fixed. A second condition also retains linear cross-products with the sequence representations. A third, freer condition retains only the feature means and ordinary covariance. No normalization is applied after rotation.

| Exposure-preserving intervention | BindingDB | BioSNAP |
|---|---:|---:|
| Movable training appearances over 96 roles | 148,136 | 119,896 |
| Appearances with changed coordinates | 82.86% | 95.68% |
| Changed among the top degree decile, including ties | 86.29% | 95.97% |
| Relative displacement at a quarter turn | .964 | 1.223 |
| Displacement after additional sequence constraints | .301 | .717 |
| Matched to exact-permutation size | .316 | .953 |
| Matched to binned-permutation size | .939 | 1.193 |

Relative displacement is the square root of summed squared changes divided by summed squared original coordinates, weighted by training appearances eligible for sign reassignment. Each of 3,072 matched angles reproduced its target displacement within numerical tolerance. Rotations can spread a change across more proteins than a corresponding permutation. In the main condition the largest total-count or positive-count weighted sum error was below 1.1 × 10⁻¹². The maximum per-protein norm change nevertheless reached .58 on BindingDB and 1.07 on BioSNAP. The constrained interventions retain fewer directions. Their effects conflate information retained with the amount of change.

[BindingDB coverage](bindingdb/turnover.tsv) · [BioSNAP coverage](biosnap/turnover.tsv)

## Primary readout and secondary controls

Values below are the aligned score minus the score of the average forecast from eight refits. Each allocation has 16 held rectangles. We give each rectangle equal weight and then average over allocations. Nominal 95% intervals use the parent study’s paired group influence calculations, preserving shared records across allocations. They exclude fitting, draw-to-draw and selection uncertainty. These are exploratory comparisons on reused development panels with no multiplicity adjustment.

| Panel and receptor features | Aligned within drug | Exposure-preserving control | Within-drug change [95%] | Within-protein change [95%] |
|---|---:|---:|---:|---:|
| BindingDB, sequence + catalogue | .51921 | .51098 | +.00823 [−.01225, .02870] | +.00489 [−.00379, .01357] |
| BindingDB, catalogue | .54138 | .51141 | +.02997 [.00256, .05738] | +.01430 [.00120, .02741] |
| BioSNAP, sequence + catalogue | .60437 | .59365 | +.01072 [.00060, .02083] | −.00340 [−.01590, .00910] |
| BioSNAP, catalogue | .60925 | .56448 | +.04478 [.02553, .06403] | +.06168 [.04177, .08158] |

The first and third rows use the predefined sequence background. On BindingDB the combined model wins on within-drug ranking in four of six allocations. BioSNAP shows five of six and a lower bound just above zero. The larger catalogue-only differences do not estimate incremental value over sequence. The BioSNAP endpoint is report recovery. BindingDB instead tests discrimination among measured responses.

| Catalogue alone, within-drug change | BindingDB | BioSNAP |
|---|---:|---:|
| Genuine exact assignment change, first eight | −.00238 [−.01297, .00821] | +.02834 [.01381, .04287] |
| Rotation at the same small displacement | +.00537 [−.00355, .01428] | +.00859 [−.00221, .01939] |
| Genuine binned change, first eight | +.04860 [.02347, .07372] | +.03862 [.01871, .05853] |
| Rotation at the same larger displacement | +.02620 [−.00003, .05243] | +.03945 [.02165, .05725] |
| Rotation also preserving sequence cross-products | +.00470 [−.00604, .01544] | −.00682 [−.01570, .00206] |

The table uses the first eight prior permutations for an equal number of fits. The earlier 12-permutation estimates remain in [the original analysis](../README.md). On BindingDB the coarse and fine exposure-preserving rotations support a role for the size of the perturbation. The coarse matched rotation exceeds the genuine coarse control by .02240 [−.00041, .04520] within drug. On BioSNAP the small matched rotation exceeds its genuine counterpart by .01975 [.00487, .03464]. Equal total movement alone does not explain all differences.

[BindingDB metrics](bindingdb/summary.tsv) · [Paired effects](bindingdb/comparisons.tsv) · [BioSNAP metrics](biosnap/summary.tsv) · [Paired effects](biosnap/comparisons.tsv)

## Two checks that limit the conclusion

**Paired preference motifs.** The 649 distinct held BindingDB four-edge cycles compare opposing preferences between the same two drugs and proteins. Here the catalogue-only model scored .37134 versus .59938 for the exposure-preserving rotation ensemble. Weighting for shared edges gave .36466 versus .58914. Restricting to disjoint groups left .36071 versus .48530, with a median of 33 motifs per packing. The primary sequence-plus-catalogue model scored .45146 versus .51618 unweighted and .53471 versus .46533 in the disjoint-group check. Neither the within-drug result nor the high rotation score establishes superior selectivity. BioSNAP has only eight distinct four-edge motifs.

**Single fit versus an ensemble.** The unmodified BioSNAP catalogue model achieved .60895 AUROC. All eight individual sequence-conditioned rotations trailed it, at .60380 to .60831. Averaging their forecasts reached .61531, an advantage of .00636 [.00208, .01065] over the original and positive in all six allocations. A performance gain after averaging can reflect reduced variance even when individual perturbed models are weaker. This comparison also uses sequence to protect a subspace of the catalogue coordinates. It cannot establish that removing catalogue evidence helps prediction.

[BindingDB motifs](bindingdb/placement.tsv) · [BioSNAP motifs](biosnap/placement.tsv) · [BindingDB single draws](bindingdb/alternatives.tsv) · [BioSNAP single draws](biosnap/alternatives.tsv)

## Practical test against the neural comparator

Adding one quarter of the sequence-plus-catalogue aligned-minus-rotated difference to the earlier Phase XX neural reference changed BindingDB AUROC by −.000143 [−.000357, .000072] and within-drug concordance by +.000739 [−.000943, .002421]. On BioSNAP these changes were −.000033 [−.000096, .000029] and +.000447 [−.000611, .001504]. These results do not support replacing either established comparator. A follow-up should distinguish the effect of averaging from the effect of protecting sequence-related structure under the same fitting budget.

[BindingDB whole-panel sensitivity](bindingdb/whole_contrasts.tsv) · [BioSNAP whole-panel sensitivity](biosnap/whole_contrasts.tsv)
