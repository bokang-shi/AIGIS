# Does matching responses inside historical panels help?

**The chosen correction modestly improved both BindingDB conditional scores but missed the pooled AUROC requirement in every allocation.** The corrected model orders 23 more same-drug and 125 more same-protein comparisons correctly across repeated appearances. It loses a net 11,156 comparisons that share neither identity. This decomposition explains why better conditional ranking need not improve the conventional benchmark.

[Design and controls](../../../../studies/km_graph/exact/votes/VOTES.md) · [Instructions](../../../../studies/km_graph/exact/votes/README.md) · [Integrity ledger](manifest.json)

## Results on the historical metric

| Panel | Method | AUROC | AP | Within drug | Within protein |
|---|---|---:|---:|---:|---:|
| BindingDB | Phase XX reference | 0.712380 | 0.584716 | 0.659506 | 0.564520 |
| BindingDB | Earlier projected increment | 0.711371 | 0.584135 | 0.656152 | 0.568920 |
| BindingDB | Ordinal correction | 0.711837 | 0.584226 | 0.660491 | 0.565568 |
| BindingDB | Observation correction | 0.712453 | 0.584668 | 0.660311 | 0.564594 |
| BindingDB | Mean reassignment correction | 0.712361 | 0.584701 | 0.660068 | 0.564539 |
| BindingDB | Equal blend correction | 0.712154 | 0.584437 | 0.660633 | 0.564733 |
| BindingDB | Uncentred ordinal correction | 0.711766 | 0.584261 | 0.661190 | 0.565506 |
| BindingDB | Protein donors only | 0.711774 | 0.584260 | 0.658131 | 0.565173 |
| BindingDB | Protein donors, support only | 0.712535 | 0.584736 | 0.659925 | 0.564731 |
| BindingDB | Compound donors only | 0.711908 | 0.584218 | 0.661444 | 0.565859 |
| BioSNAP | Phase XX reference | 0.846976 | 0.858329 | 0.821624 | 0.753632 |
| BioSNAP | Earlier projected increment | 0.847055 | 0.858289 | 0.821945 | 0.753384 |
| BioSNAP | Ordinal correction | 0.846908 | 0.858255 | 0.821684 | 0.753517 |
| BioSNAP | Observation correction | 0.846970 | 0.858322 | 0.821419 | 0.753645 |
| BioSNAP | Mean reassignment correction | 0.846980 | 0.858329 | 0.821925 | 0.753624 |
| BioSNAP | Equal blend correction | 0.846940 | 0.858287 | 0.821472 | 0.753604 |
| BioSNAP | Uncentred ordinal correction | 0.846890 | 0.858237 | 0.821692 | 0.753617 |
| BioSNAP | Protein donors only | 0.846838 | 0.858177 | 0.821839 | 0.753333 |
| BioSNAP | Protein donors, support only | 0.846962 | 0.858316 | 0.821295 | 0.753645 |
| BioSNAP | Compound donors only | 0.846968 | 0.858315 | 0.822003 | 0.753446 |

The best BindingDB AUROC among these 39 increments is .712535. This is the protein-donor **observation-only** correction. Its gains over Phase XX are +.000155 in AUROC, +.000020 in AP, +.000418 within drugs and +.000211 within proteins. All four nominal paired intervals include zero. The AUROC interval is [−.000142, +.000452], with increases in 5/6 allocations and 14/24 omitted groups on each axis. The AP change is positive in 2/6 allocations. After averaging predictions over the entire cohort, the four changes are +.000012, −.000120, −.000107 and +.001804. These are small selected effects. Two single shuffled assignments also improve all four rectangle point estimates. This gives no basis to promote the observation score or to claim a specific response benefit.

The [earlier cross-source leaders](../../../crossed/PERMUTATIONS.md) remain stronger by these development point estimates. Those methods use extra source supervision. This experiment uses only historical evidence within each receiving task. The baselines and corrections do not define a comparison with an external model on a different split.

## Effect of the specified ordinal correction

| Panel | Change from Phase XX | Estimate | Paired interval | Positive / 6 | Avg. predictions, whole panel |
|---|---|---:|---:|---:|---:|
| BindingDB | AUROC | -0.000543 | [-0.000964, -0.000121] | 0 | -0.000564 |
| BindingDB | AP | -0.000489 | [-0.001005, +0.000027] | 0 | -0.000152 |
| BindingDB | Within drug | +0.000984 | [-0.000504, +0.002472] | 5 | -0.000232 |
| BindingDB | Within protein | +0.001048 | [-0.000647, +0.002744] | 5 | +0.005252 |
| BioSNAP | AUROC | -0.000068 | [-0.000129, -0.000008] | 0 | -0.000065 |
| BioSNAP | AP | -0.000074 | [-0.000128, -0.000020] | 0 | -0.000070 |
| BioSNAP | Within drug | +0.000061 | [-0.000518, +0.000639] | 3 | -0.001300 |
| BioSNAP | Within protein | -0.000115 | [-0.000581, +0.000351] | 3 | -0.000051 |

The last column reports the difference after averaging the six held predictions per record and rescoring the complete table. In BindingDB this yields an intriguing within-protein gain, but the within-drug result reverses and AUROC still declines. Across omitted groups on the original metric, the within-protein gain occurs in 13/24 drug and 12/24 protein partitions. The within-drug gain occurs in 14/24 and 15/24. The BioSNAP ordinal correction also decreases AUROC in all six assignments.

## Why AUROC moved the other way

| Panel | Comparison shares | Comparisons | Corrected | Lost | AUROC contribution |
|---|---|---:|---:|---:|---:|
| BindingDB | Drug | 15,236 | 38.0 | 15.0 | +0.0000011 |
| BindingDB | Protein | 250,081 | 840.0 | 715.0 | +0.0000037 |
| BindingDB | Neither | 19,885,177 | 35,377.0 | 46,533.0 | -0.0005476 |
| BioSNAP | Drug | 13,708 | 8.0 | 5.0 | +0.0000002 |
| BioSNAP | Protein | 28,677 | 14.0 | 12.0 | +0.0000001 |
| BioSNAP | Neither | 9,213,603 | 2,745.0 | 3,406.0 | -0.0000685 |

These are repeated comparisons in the 96 rectangles, with half credit for ties. Corrected and lost counts are relative to the neural reference. Each AUROC contribution divides the net correction by **all** positive–other comparisons in that rectangle, then averages the resulting fractions. The three contributions reconstruct each panel’s AUROC change before rounding. BindingDB includes 7,006 mixed drug and 3,246 mixed protein appearances across rectangles. BioSNAP includes 6,642 and 5,873. Repetition is accounted for in the paired analysis.

## When signs and observation patterns disagree

| Panel | Comparison shares | Agreement | Accuracy in agreement | Ordinal wins in disagreement | Anchor wins in disagreement |
|---|---|---:|---:|---:|---:|
| BindingDB | Drug | 55.29% | 68.03% | 40.94% | 69.32% |
| BindingDB | Protein | 53.75% | 55.39% | 52.40% | 56.10% |
| BindingDB | Neither | 55.10% | 62.47% | 38.09% | 72.30% |
| BioSNAP | Drug | 76.01% | 78.33% | 46.11% | 78.53% |
| BioSNAP | Protein | 72.38% | 76.32% | 46.47% | 70.16% |
| BioSNAP | Neither | 75.16% | 78.23% | 44.41% | 80.47% |

The raw response and observation votes agree much more often in BioSNAP. In BindingDB the response vote is on the correct side of 52.40% of their disputed same-protein decisions, but only 38.09% of the disputed comparisons sharing neither endpoint. The neural reference is stronger on both disputed sets. These descriptive frequencies concern all repeated pair appearances, independent of the quarter-weight correction. Tied raw votes remain in the coverage denominator and are excluded from the agreement and disagreement subsets. The remaining question is whether eligible-history calibration can identify which votes deserve more weight.

## What the comparison estimates

There are 14,928 measured BindingDB pairs, 5,640 active, and 9,766 BioSNAP development pairs, 5,001 reports. BioSNAP’s comparison class consists of sampled nonreports. A high score there can reflect observation patterns. It provides no proof of weak biological response. Every outer learner omits both receiving identity clusters, with all six earlier allocations and sixteen rectangles per allocation. The separate challenge remains closed.

For each proposed compound–protein pair, ask whether the compound is more similar to an active than to a weak partner within one historical protein’s panel. Every positive–other pair contributes a vote. A tie contributes half. Transfer the votes using receptor similarity and a reliability weight, subtract the same compound’s broad tendency to resemble positives and reverse the roles to get the other direction. The primary predictor adds one quarter of the average centred vote to the existing neural reference. The support comparison omits the signs entirely, scores proximity to observed or sampled records and uses all historical panels. It tests a different mechanism from the individual within-panel label reassignments.

**Two summaries answer different questions.** The benchmark pools candidate pairs within each held rectangle, computes the metric, and averages over all 96 rectangles. The conditional columns give each mixed entity in its rectangle equal weight. The pair-weighted counterparts give each active–other decision equal weight inside its rectangle. A second analysis averages the six independently held-out forecasts of each record before scoring the whole panel. Different calibration across roles can reverse small gains.

Nominal paired 95% intervals combine the archived chemical and protein cluster influence estimates conditional on the issued scores. Repeated allocations overlap. Positive-allocation and partition counts measure stability, without turning repeated rows into independent samples. The [468-effect sensitivity](corrections.tsv) uses a Bonferroni width for all 39 corrections, two cohorts and six metrics. No positive correction effect clears that wider bound. The sensitivity cannot undo the earlier use of these development labels.

[BindingDB paired estimates](bindingdb/comparisons.tsv) · [BioSNAP paired estimates](biosnap/comparisons.tsv) · [Response and support votes](agreement.tsv) · [Partition stability](bindingdb/stability.tsv)
