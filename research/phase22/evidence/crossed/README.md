# Double-cold transfer within the established catalogue

The [donor-transfer follow-up](TRANSFER.md) and [repeated sign controls](PERMUTATIONS.md) supersede the first-pass model choices below. Both retain the original partition and offer separate pooled sensitivity estimates.

Both axes are unseen to each fitted model. A training pair is eligible only if its molecule cluster and its protein cluster both lie outside the corresponding assessment groups. Each of six allocations produces sixteen held rectangles. The same 14,928 BindingDB development pairs (5,640 positive) or 9,766 BioSNAP pairs (5,001 positive) recur across allocations. The separate independent challenge was left closed.

The historical score is the mean over sixteen within-rectangle metrics, then over six allocations. AUROC here pools pairs **within** each rectangle. Computing one ROC curve after concatenating scores from independently fitted models would answer a different question. Within-molecule and within-protein scores give each eligible entity with both labels equal weight in its rectangle. The pair-weighted variants are in the same tables.

| Data | Development model | AUROC | AP | Within molecule | Within protein |
|---|---|---:|---:|---:|---:|
| BindingDB | Phase XX | 0.712380 | 0.584716 | 0.659506 | 0.564520 |
| BindingDB | Reassigned blend | 0.712639 | 0.584738 | 0.656044 | 0.564944 |
| BindingDB | Ordering peak | 0.706658 | 0.579393 | 0.663297 | 0.561898 |
| BindingDB | Attention alone | 0.576103 | 0.458139 | 0.587361 | 0.523613 |
| BioSNAP | Phase XX | 0.846976 | 0.858329 | 0.821624 | 0.753632 |
| BioSNAP | Conditional blend | 0.847356 | 0.858701 | 0.820669 | 0.753674 |
| BioSNAP | Aligned blend | 0.847116 | 0.858483 | 0.822629 | 0.756058 |
| BioSNAP | Attention alone | 0.788328 | 0.797449 | 0.775236 | 0.678181 |

The BindingDB numerical peak is a small blend with a reassigned control. It gains 0.000259 AUROC and loses 0.003463 in within-molecule ordering. A randomised contribution winning this search offers weak support for a mechanistic change. On BioSNAP the conditional blend improves AUROC in all six allocations. Its paired difference is 0.000380 (95% interval −0.000107 to 0.000866). The aligned blend gives up a little of that gain and improves all four displayed metrics against the earlier comparator. All blends were selected on development outcomes.

## What aligned proteins contribute

Hold the training and evaluation axes fixed and refit against reassigned protein profiles. Each cell below is aligned minus reassigned. The estimates isolate protein identity and its relationship to measured pairs within each learner. They do not measure the incremental gain of replacing a stronger incumbent. In particular, the standalone neural model on BindingDB remains well below the earlier classifier.

| Data | Learner | Δ AUROC | 95% interval | Δ within molecule | 95% interval |
|---|---|---:|---:|---:|---:|
| BindingDB | Nested density | +0.04561 | +0.01014 to +0.08107 | +0.06973 | +0.03409 to +0.10536 |
| BindingDB | Variance model | +0.11311 | +0.06043 to +0.16580 | +0.09072 | +0.05212 to +0.12933 |
| BindingDB | Attention | +0.05324 | +0.00321 to +0.10327 | +0.06408 | +0.03148 to +0.09668 |
| BioSNAP | Nested density | +0.25776 | +0.22248 to +0.29304 | +0.27778 | +0.25206 to +0.30351 |
| BioSNAP | Variance model | +0.28487 | +0.24235 to +0.32740 | +0.32264 | +0.29554 to +0.34974 |
| BioSNAP | Attention | +0.25117 | +0.21780 to +0.28454 | +0.28558 | +0.26300 to +0.30815 |

The contrast is much larger on BioSNAP across all three learners. The two datasets differ in negative sampling and support. These data alone do not identify a single causal explanation. Additional losses within molecule and protein can increase pooled discrimination without helping both kinds of ranking.

## Reproduction

- The [training and evaluation code](../../studies/crossed/) uses a second, inner double exclusion for density features, restricted likelihood for the variance model and bidirectional attention over chemical and protein views for the neural model.
- The [shared aggregation code](../../../phase20/crossed/score20.py) computes paired influence estimates clustered on the two axes, averaged over allocations before constructing the normal intervals. These descriptive intervals do not account for selecting variants and weights. Positive counts in the paired tables count allocations and are bounded by six.
- The folders `densityA`, `remA` and `attnA` contain a `bindingdb` and a `biosnap` directory. Each includes all configurations in `summary.tsv`, the six allocations in `seeds.tsv`, paired contrasts in `comparisons.tsv`, eligible counts in `support.tsv` and digests in `receipt.json`. The prediction matrices and private fit records remain with the private study archive.

The external benchmarking protocol and the clinical interpretation of response measurements are separate. No cross-protocol win is inferred here.

## Motif interactions and a molecule-wide shift

This test pairs five chemical dictionaries with short and long protein words, screens their recurrent combinations in the retained training rectangle, and fits both within-axis preference and ordinary classification objectives. It compares the correct alignment with reassignment. The [first run](dxReadB/bindingdb/summary.tsv) fits 384 component packets per dataset. A [four-repeat reconstruction](dxReadC/bindingdb/summary.tsv) averages 1,536 packets per dataset over the same 96 evaluation cells. These are repeated fits of the same observations.

On BindingDB the smaller aligned compound offset raised AUROC from .712380 to .712573. The difference was +.000193 [−.000760, +.001146] with four of six allocations improving. The larger offset reached AP .586035 and within-protein AUROC .567785. Its [within-protein change](dxReadC/bindingdb/comparisons.tsv) of +.003265 [−.005251, +.011781] was smaller than the first run's +.004554. A molecule-wide offset cannot change the order of targets for that molecule. The full interaction correction reached .661612 within drug but dropped overall AUROC to .710213.

The [BioSNAP interaction correction](dxReadC/biosnap/summary.tsv) at the smaller weight reached .846997 AUROC and .858361 AP. These changes supply no clear pool-level advantage. Retain the motifs as a conditional ranking hypothesis. The `pooled` tables are a separate analysis of one averaged score per pair. The historic convention averages the metrics of each assessment rectangle separately.

## Landmark forests and paired logistic objectives

A second comparison fits two randomised-forest configurations in each of the 96 assessment cells per dataset. Each uses seven matched feature banks. The paired logistic experiment fits seven objective variants in six representation settings per cell. Both read the same training-only intersections. A separate processor validates the six allocations before summarising them.

| Data | New study | Highest AUROC with earlier model available | Best within-drug result | Best within-protein result |
|---|---|---:|---:|---:|
| BindingDB | [Forests](forestReadA/bindingdb/summary.tsv) | .712380 | .661549 | .568006 |
| BindingDB | [Logistic](logitReadA/bindingdb/summary.tsv) | .712380 | .660878 | .568351 |
| BioSNAP | [Forests](forestReadA/biosnap/summary.tsv) | .846981 | .822756 | .755545 |
| BioSNAP | [Logistic](logitReadA/biosnap/summary.tsv) | .846976 | .822283 | .756707 |

Each column selects its own method. Neither study improves the leading AUROC across the programme. On BioSNAP, the strongest within-protein logistic correction uses the chemistry-only component. On BindingDB, an alignment contrast helps within-drug ranking and a conditional objective helps within-protein ranking. The two corrections transfer differently across the two benchmark populations.

The [cross-source follow-up](TRANSFER.md) trains on additional development records after excluding overlapping auxiliary clusters. It improves the balance across the four principal metrics in both studies. Keep those training resources separate when comparing against other methods.
