# F5 • Can early-recovery learning reduce the price of screening?

## Design

Reuse the 750 inner models from the signed near-complete study. The original 25 outer blocks always omit the receiving receptor and all 775 training pairs in its block. Within the remaining 18,600 pairs, five additional omissions remove exactly 3,720 training records each. A previously fitted model in one such cell had 14,880 records available. Recover its six scores on the 3,720 inner examples it never saw. Reproduce every previously issued margin on the outer examples before accepting the inner scores.

Concatenate the five inner cells. Each outer block therefore supplies 18,600 training examples for second-stage fitting, each with six predictions generated without its own receptor. Every training role and every feature transformation respects the outer omission. No validation or assessment labels are present at the fitting site. The earlier 25 full references do not participate. Earlier outputs and all deployed models remain read-only.

## Mechanism

Use the average of the six earlier margins as an offset. Fit a regularised gradient-boosted residual using the two separate objective means, their within-start dispersion and disagreement, the coverage of historical receptor neighbours, the direct ligand support and the contrast with distinct-ligand support. The same features and three training starts apply to each objective.

The partial ranking loss adds squared hinge comparisons to the mean binary cross-entropy. For each reported example with score `x` compare to the upper fraction `f` of sampled non-reports by current score `s`, weighted equally inside boundary ties. Each pair contributes `0.5 max(0, 1+s−x)²`. Average across the comparisons and multiply by 0.20. Recompute the upper set each boosting round. Evaluate the exact pair gradients and diagonal curvature from sorted cumulative counts and sums. No approximate negative subsample is needed. Include a matched pure logistic control, all-pairs ranking, a wider 20% tail, the principal 5% tail and a 5% tail augmented with within-ligand and within-receptor comparisons. This benchmark separates reports from sampled non-reports, which do not establish inactivity.

## Predetermined decisions

The principal policy is `early_consensus`. Average three 5%-tail residual predictions within a reference and then average five inner references. Hold both training and assessment roles to the same forecast counts. A query uses 30 earlier margins and 15 residual evaluations. The reference `binary_consensus` changes only the training objective. The same-work `global_consensus` replaces the selected upper 5% with all sampled pairs. `base_consensus` applies the same bank mixture without adding a residual. Report the separate one-bank route chosen by an independent hash of the query sequence. It uses six earlier margins and three residual evaluations. Keep a conservative pooled lower-margin sensitivity within each arm. Nominate no experimental policy for deployment.

For every score apply the highest threshold attaining maximum Matthews correlation on the 2,768 official validation pairs with complete tie blocks. Compare all scores on the 5,340 previously inspected development examples at these thresholds and at equal workloads. The 1,629-call workload and the 1,540-report diagnostic are defined by the earlier Komet result. Only the former can be calculated as a decision without the assessment labels. Compare partial ROC recovery at a 5% sampled-call rate and conditional ranking by ligand and receptor. Use the same 4,096 paired product resamples, with threshold re-estimation as a separate sensitivity. Treat the new estimates as exploratory. The independent panel remains closed.
