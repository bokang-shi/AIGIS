# What survives averaging under matched computation?

**Averaging perturbed catalogue representations improved BioSNAP report recovery even when both arms used eight fits.** The exact product model gained .005842 AUROC and .009561 within-drug concordance. The same perturbation on measured BindingDB pairs changed AUROC by −.003840. On that panel the more promising lead is a separate correction for ranking compounds at a fixed receptor, with a trade-off in other metrics.

[Technical plan and replay](../../../../studies/km_graph/exact/shrink/README.md) · [Earlier rotations](../rotations/README.md) · [Digest ledger](manifest.json)

## Hold the fitting budget constant

For one historical molecular landmark set, the [earlier](../rotations/README.md) BioSNAP product learner reached .60895 AUROC. Each of eight individual quarter-turns in training receptor space performed worse. Their mean forecast reached .61531. The original comparison gave the perturbed approach eight estimates to average and the baseline just one.

Now give each arm the same eight molecular landmark draws. Every role samples 64 slots with replacement from its own eligible molecules. Keep the original protein catalogue, project its residual component away, rotate that component by a seeded quarter-turn, use sequence only, or combine sequence and catalogue views. Projection and rotation act on the training receptors within groups of equal feature availability and catalogue membership. They protect historical exposure and linear sequence relationships. Receiving coordinates stay unchanged. The product learner uses only training contrast directions that preserve each endpoint's totals.

| Panel | Product model | Mean fit AUROC | Final AUROC | Final AP | Within drug | Within protein |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BindingDB | Original, fixed | Single fit | .53417 | .42364 | .54138 | .50707 |
| BindingDB | Quarter turn, fixed | .52996 | .53086 | .42251 | .53668 | .50422 |
| BindingDB | Original, draws | .53455 | .53561 | .42422 | .54229 | .50838 |
| BindingDB | Quarter turn, draws | .52970 | .53177 | .42138 | .53839 | .50471 |
| BindingDB | Projection, draws | .52962 | .53046 | .42011 | .53661 | .50557 |
| BindingDB | Sequence, draws | .51555 | .51610 | .41536 | .52156 | .49506 |
| BindingDB | All views, draws | .52106 | .52174 | .41479 | .51924 | .49689 |
| BioSNAP | Original, fixed | Single fit | .60895 | .62156 | .60925 | .57427 |
| BioSNAP | Quarter turn, fixed | .60606 | .61531 | .63110 | .61607 | .58360 |
| BioSNAP | Original, draws | .60927 | .61031 | .62275 | .61178 | .57590 |
| BioSNAP | Quarter turn, draws | .60600 | .61615 | .63172 | .62134 | .57916 |
| BioSNAP | Projection, draws | .60826 | .60925 | .62075 | .60923 | .57646 |
| BioSNAP | Sequence, draws | .59951 | .60038 | .61044 | .59623 | .58764 |
| BioSNAP | All views, draws | .61043 | .61127 | .62735 | .60522 | .57790 |

Mean fit AUROC averages eight metrics. Final AUROC scores the mean of the eight forecasts. The mean and final columns are distinct estimands. AP denotes average precision. Within drug gives one vote to each mixed compound in its held rectangle. Within protein gives one vote to each mixed receptor. Ties get half credit. All metrics first average 16 held rectangles per allocation and then six allocations of the same records.

The primary BioSNAP comparison of rotated versus unmodified catalogue forecasts with new molecular landmarks gave +.005842 AUROC [.001438, .010245] across all six allocations. Average precision rose .008968 [.004399, .013536] and within-drug concordance .009561 [.000243, .018880]. AUROC increased in 18 of 24 chemical partitions and 19 of 24 receptor partitions. Dropping the strongest partition on each axis left +.005243 and +.005102. Matched perturbation on BindingDB instead gave −.003840 [−.009229, .001550].

Individual rotated BioSNAP fits averaged .60600 AUROC against .60927 for the unmodified draws. Averaging their scores, then measuring AUROC, added .01015 over the mean individual metric, compared with .00103 for the unmodified fits. The data support a benefit from prediction diversity. Deterministic projection alone fell .001054 [−.005790, .003682] below the unmodified ensemble. The rotation effect under new molecular draws differed from the earlier fixed-landmark effect by only −.000520 [−.010455, .009414] under a conservative single-comparison bound.

The rotated ensemble still fell below the earlier functional-only and physical-network models on BioSNAP AUROC, .62805 and .62848 respectively. Its within-drug .62134 was higher than .61323 and .61961 on those controls. These are retrospective comparisons across unequal fitting budgets.

[Matched landmark contrasts](landmarks.tsv) · [BindingDB dispersion](bindingdb/dispersion.tsv) · [BioSNAP dispersion](biosnap/dispersion.tsv) · [BindingDB paired changes](bindingdb/comparisons.tsv) · [BioSNAP paired changes](biosnap/comparisons.tsv)

## Can a new interaction score improve a neural model?

The surface model uses every eligible training record. It fits a constant, 18 chemical components, 18 protein components and 324 products between the two sets. Half the loss comes from ordinary squared error. Each axis contributes one quarter through within-entity ranking. The matched additive model omits the products and refits the main effects. Its difference from the surface therefore also reflects changes in those main effects. The fixed use test adds one quarter of the difference between the projected surface and its additive fit to the archived Phase XX comparator without further tuning.

| Panel | Model | Whole AUROC | AUROC | AP | Within drug | Within protein |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BindingDB | Neural comparator | .76849 | .71238 | .58472 | .65951 | .56452 |
| BindingDB | Projected surface | .53012 | .53965 | .43480 | .54781 | .50452 |
| BindingDB | Main effects | .54324 | .55007 | .44987 | .55931 | .49780 |
| BindingDB | Full surface | .53878 | .54473 | .44506 | .55682 | .51544 |
| BindingDB | Comparator + ¼ increment | .76691 | .71137 | .58414 | .65615 | .56892 |
| BioSNAP | Neural comparator | .86527 | .84698 | .85833 | .82162 | .75363 |
| BioSNAP | Projected surface | .77617 | .74664 | .73669 | .73966 | .67552 |
| BioSNAP | Main effects | .72256 | .70151 | .68040 | .70165 | .61684 |
| BioSNAP | Full surface | .75235 | .72795 | .71854 | .72184 | .66805 |
| BioSNAP | Comparator + ¼ increment | .86533 | .84706 | .85829 | .82194 | .75338 |

Whole AUROC first averages forecasts over allocations, then assesses all pairs together. This sensitivity can combine different score scales. The separate AUROC column retains the original equal-rectangle convention. Projected surface and main effects share projected catalogue inputs. Full surface uses both original sequence and catalogue features.

| Panel | Metric | Change [95%] | Positive allocations | Drug | Drop best | Protein | Drop best |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BindingDB | AUROC | −.001008 [−.002388, +.000371] | 2/6 | 8/24 | −.001313 | 9/24 | −.001241 |
| BindingDB | Within drug | −.003354 [−.007600, +.000891] | 3/6 | 9/24 | −.004155 | 9/24 | −.004114 |
| BindingDB | Within protein | +.004400 [+.000162, +.008638] | 6/6 | 15/24 | +.003541 | 18/24 | +.003654 |
| BioSNAP | AUROC | +.000079 [−.000128, +.000286] | 4/6 | 15/24 | +.000053 | 15/24 | +.000053 |
| BioSNAP | Within drug | +.000321 [−.001132, +.001775] | 3/6 | 11/24 | +.000015 | 11/24 | −.000066 |
| BioSNAP | Within protein | −.000248 [−.001650, +.001154] | 3/6 | 11/24 | −.000568 | 9/24 | −.000625 |

Drug and protein columns count positive changes across 24 held partitions of each axis, four per allocation. Each partition contains four rectangles. The adjacent columns give the mean change after omitting its strongest partition. These overlapping diagnostics do not provide independent confidence estimates.

**The interaction term has value on BioSNAP.** The projected surface exceeded the matched additive fit by .045128 AUROC [.025621, .064636], .056289 AP [.035468, .077109], .038013 within drug [.021593, .054432] and .058685 within protein [.036430, .080941]. Each change was positive in all six allocations. BindingDB AUROC instead changed by −.010424 [−.031404, .010555]. The two databases have different sampling schemes and outcomes.

**Utility beyond the neural comparator is narrower.** The projected quarter correction on BindingDB improved ranking of compounds for a fixed protein in all six allocations. Its +.004400 gain spans [.000162, .008638] under the nominal paired calculation. Weighting individual compound pairs equally weakened the gain to +.001191 [−.003597, .005979]. Within-drug ranking fell .003354 and AUROC fell .001008. On 649 observed four-edge preference motifs, unweighted concordance changed from .51618 to .51156. None of the 39 corrections raised the primary BindingDB AUROC.

On BioSNAP an exploratory quarter-weight addition of the entire projected surface improved all four leading metrics. AUROC rose .000169 [−.000012, .000350] and within-drug concordance rose .001672 [.000051, .003294], each positive in six of six allocations. The latter effect reversed to −.001529 in the whole-panel comparison. The largest AUROC was .847253 after adding the full projected-minus-original surface difference, a gain of .000277 [.000003, .000552] with a .000438 loss within protein. These are post hoc candidates. Among all 468 corrections and metrics, no simultaneous lower bound exceeded zero.

Keep the protected comparator. If a new measured panel becomes available, test a correction restricted to compound ranking within each receptor and hold target ordering for individual drugs fixed. For report recovery, retain the rotation ensemble as a diversity control and test the interaction term against a strong matched nonlinear comparator.

[BindingDB partitions](bindingdb/partitions.tsv) · [BioSNAP partitions](biosnap/partitions.tsv) · [BindingDB stability](bindingdb/stability.tsv) · [BioSNAP stability](biosnap/stability.tsv) · [All 468 correction comparisons](corrections.tsv)

## Limits of inference

BindingDB contains 14,928 records, 5,640 of them in the higher measured response class. BioSNAP compares 5,001 reports with 4,765 sampled nonreports of unknown biochemical activity. The chemical and protein identities and their respective clusters are disjoint between training and each receiving rectangle. Neither benchmark is a full-catalogue target retrieval experiment. Both panels were used for development before this investigation.

For each of 192 held rectangles, 126 fitted outputs cover 42 feature configurations under three learners. There are 24,192 fitted outputs across both panels. Each completed model set was checked and issued before the present scoring pass. The archive stores projected fixed-fit coefficients, landmark draws, all role receipts, coefficient digests and aggregate results. It supports regeneration of other comparisons.

Paired intervals use the earlier two-axis cluster procedure and combine influence contributions on the same records across allocations. Unless otherwise specified they are nominal 95% intervals conditional on the fitted scores. Whole-panel differences, score changes in 649 BindingDB four-edge motifs, and subgroup or best-of-family results are exploratory. BioSNAP has only eight such motifs. The wider sensitivity applies a two-sided Bonferroni calculation across 39 corrections, six metrics and two panels. It does not account for development selection before this study.

[BindingDB aggregate scores](bindingdb/summary.tsv) · [BioSNAP aggregate scores](biosnap/summary.tsv) · [BindingDB preference motifs](bindingdb/placement.tsv) · [BioSNAP preference motifs](biosnap/placement.tsv)
