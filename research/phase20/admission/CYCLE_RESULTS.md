# Preserving historical active and weak counts

## The result depends on which proteins are held back

The historical response residual discriminated some measured signs when retained proteins could use their own history. It failed to retrieve new families. The distinction matters because a correct comparison of two supplied measurements need never affect a top ten.

We used [historical signed C/P records](HISTORY_REGISTER.md), [protein and family omissions](FAMILY_HOLDOUT.md), the [exact-margin design](CYCLE.md), [residual fit](CYCLE_LOSS.md) and [ranking procedure](CYCLE_ISSUE.md). The later Original development roster had 18,323 eligible molecules, including 14,631 with at least one positive. Of 31,224 observed pairs, 29 lacked a scored receptor under the synthetic holdout definition, leaving 18,121 active and 13,074 measured weak. The full-axis experiment without omissions is separate. The independent reserves were unused.

Among 637,738 historical cells with consistent alias-level signs, 172,967 could change sign while preserving each molecule's and protein's historical margins. These cells covered 46,493 molecules and 1,119 proteins. We projected out historical molecule and protein intercepts on measured addresses, fitted the molecular interaction, and compared it to the same fit after reversing alternating cycles. Absent assays never become weak measurements. Scoring can include a ligand–protein pair without an assay. In ranking, an unmeasured result consumes a slot and contributes no known active or weak hit. The statistical sign analysis includes only measured pairs.

## Competition for ten slots

The first two rows pool five disjoint recipient folds per regime. Each has 179 eligible receivers. The sixth split is reported separately. The very large Pfam-connected component is a single family block. Protein splits keep exact sequences together. All rows count held measurements only, showing active / weak.

| Omission and split | Available | Prior in 2,117 | Interaction in 2,117 | Prior among receivers | Interaction among receivers |
|---|---:|---:|---:|---:|---:|
| Family, five smaller | 4,404 / 3,631 | 2 / 4 | 2 / 5 | 332 / 392 | 325 / 388 |
| Protein, five smaller | 7,373 / 5,318 | 273 / 354 | 288 / 357 | 1,503 / 1,171 | 1,498 / 1,181 |
| Family, large | 13,717 / 9,443 | 3 / 3 | 3 / 3 | 157 / 87 | 159 / 88 |
| Protein, large | 10,748 / 7,756 | 158 / 161 | 164 / 159 | 450 / 472 | 450 / 475 |

In the five smaller family splits, two active hits came from two receptors in two family components. Protein omission gave 288 active hits across 29 proteins in six components, the same breadth as its prior. Counting collateral replacements across *all* competing proteins changes the conclusion further. Family omission gained three and displaced five actives, with four weak gains and ten weak losses. Protein omission gained 33 and displaced 19 actives, with 13 weak gains and 17 weak losses. Average MAP changes were −.000016 and −.000040 respectively. The same library was scored under five different omissions, so these list totals cannot be interpreted as five independent experiments.

## Conditional sign preference

In each mixed protein × chemistry group we calculated the fraction of active–weak comparisons ordered correctly, giving ties half credit. The contrast is the genuine interaction minus the average of two constrained sign controls. Intervals group strata by protein family component.

| Regime | Mixed strata | Components | Contrast | 95% interval |
|---|---:|---:|---:|---:|
| Family omission, smaller | 175 | 75 | +.028514 | −.035196 to +.092223 |
| Protein omission, smaller | 260 | 43 | −.014375 | −.061573 to +.032822 |
| No omission, full axis | 611 | 77 | +.028620 | +.012005 to +.045234 |

The last comparison uses direct coefficients where available and inferred coefficients elsewhere. It reached .538287 versus .509668. Against donor reassignment, the difference was +.009807 [−.016462, +.036076]. Ranking the full axis in this reduced experiment reached .332390 MAP against its own .312021 prior. This is well below the stronger original system. The [direct-coefficient study](SEATING_RESULTS.md) tests 18 fresh assignments and a source-conditioned contrast on the same development benchmark.

## Checks and receipts

A dense synthetic test of the projected fit gave residual projection error below 6 × 10⁻¹⁵ and coefficient discrepancy below 2 × 10⁻⁷. The [reader](cycle_read20.py) checks the eligible target map, role-specific inclusion and reproduced order. The historical register from job 346014 had SHA-256 `7fe4879030686c19bf806fa88d2f0a2d96cac81ba6e21d0646d6527aeecd7a0b`. Jobs 346027 and 346050 produced fitted and projected models. Job 346067 closed `results/admission/cycles_A/study/assessment.json` with SHA-256 `8049da7b994ff2f40dd8a7965d2826050f5ff6a8327b43d8b81a926eb6579a69`. The [evaluation plan](CYCLE_TEST.md) defines measured-only and competition endpoints separately.
