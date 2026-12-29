# Which double-cold gains survive a different donor permutation?

The [source transfer study](TRANSFER.md) removes shared entities along both axes. This follow-up separates a change in each molecule’s or protein’s baseline score from a change specific to pairing them. All comparisons use the original six development allocations. No independent challenge was opened.

## Three findings worth retaining

1. **BindingDB improves numerically on all four main metrics under two donor exclusions.** Subtracting the mean of 64 globally shuffled auxiliary label maps from the aligned one produces .713613 AUROC under the strict exclusion. Under the distinct exclusion, a conditional score with within-compound shuffles reaches .714970 with .590308 AP. The latter improves AP across all six allocations. Its paired difference is +.005592 [−.000074, +.011258]. The effect on AUROC is +.002591 [−.001987, +.007168].
2. **The highest early AUROC depended on one permutation.** The first strict contrast reached .715363 with .590791 AP and a decrease of .002601 within drugs. Among 64 global draws including the original, 3 reached at least that AUROC and 28 improved over the historical predictor. The empirical 2.5th and 97.5th percentiles were .709003 and .715541. Under the distinct exclusion the same first draw yielded .709374. Keep this as evidence of sensitivity. Neither the permutation range nor these frequencies are confidence bounds for external performance.
3. **BioSNAP shows the most consistent within-molecule improvement.** Pairing the signed donor map with the source regression after subtracting its drug offset reached .828342 [paired gain +.002010 to +.011427]. The gain was positive in six allocations. Within-protein performance changed by +.000226 [−.003891, +.004342]. The regression changes several features and the estimator. This result cannot isolate biological information alone.

| Development data | Policy | AUROC | AP | Within molecule | Within protein |
|---|---|---:|---:|---:|---:|
| BindingDB, 14,928 | Phase XX | .712380 | .584716 | .659506 | .564520 |
| BindingDB | [Strict, signed minus mean global](negateX/bindingdb/summary.tsv) | .713613 | .587116 | .661848 | .574606 |
| BindingDB | [Strict, conditional minus within-molecule mean](negateX/bindingdb/comparisons.tsv) | .714664 | .589495 | .666674 | .564150 |
| BindingDB | [Distinct, signed minus within-molecule mean](negateY/bindingdb/summary.tsv) | .714807 | .588791 | .664882 | .572596 |
| BindingDB | [Distinct, conditional minus within-molecule mean](negateY/bindingdb/comparisons.tsv) | .714970 | .590308 | .663605 | .572153 |
| BioSNAP, 9,766 | Phase XX | .846976 | .858329 | .821624 | .753632 |
| BioSNAP | [Strict, signed minus mean global](negateX/biosnap/summary.tsv) | .847293 | .858783 | .822286 | .754687 |
| BioSNAP | [Strict, signed and adjusted regression](centralX/biosnap/summary.tsv) | .848675 | .859185 | .828342 | .753858 |

The development estimand first averages the sixteen doubly held rectangles of each allocation, then averages allocations. A separate pooled sensitivity averages the six forecasts of each pair before assessment over the whole cohort. With that aggregation the distinct BindingDB conditional policy rises from .768491 to .768858 AUROC and from .617307 to .620303 AP, while within-protein ordering falls from .553257 to .550492. The BioSNAP adjusted regression improves pooled AUROC from .865270 to .866232 but lowers within-molecule ordering from .829655 to .828052. Use [the BindingDB sensitivity](negateY/bindingdb/pooled.tsv) and [BioSNAP sensitivity](centralX/biosnap/pooled.tsv) to avoid claiming a gain irrespective of score calibration across models.

## Controls and reproducibility

[Offset analysis](../../studies/crossed/EXCHANGE.md) reproduces the learned forecast before any adjustment. For each held molecule, score 64 randomly selected distinct training proteins. Use the analogous procedure for held proteins and subtract the mean on the 64 by 64 training cross. No fitted partner or donor sign is chosen using recipient test labels.

[Permutation analysis](../../studies/crossed/SIGNS.md) keeps the support graph, degree weights, rank-128 factorisation and random seed for the factorisation fixed. Permutation takes place before projection onto the recipient and before any combination with the old predictor. Each group of 64 controls shuffles globally, within molecules or within proteins. These last two preserve the respective donor’s observed sign counts. For each assignment the 1.30 multiplier, omission-specific training centring, scoring scope and partner identities stay fixed. All three permutations are evaluated for both donor exclusions and both benchmarks, giving 768 individual controls. The forecast from the average control and the average metric across controls are different quantities.

[Recipes for the offsets](../../studies/crossed/central.json) and [recipes for the repeats](../../studies/crossed/negate.json) identify sources, checksums and arguments. The repeat analysis uses the corrected matrix-broadcast reader. Earlier failed readers produced no graded comparison. All model selection here is exploratory. Paired intervals account for the two grouping axes, conditional on the chosen method and these records, without search correction.
