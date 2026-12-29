# Nested similarity learning under two simultaneous exclusions

The main improvement was within-drug discrimination on the **six separate BindingDB allocations**. It did not carry over after averaging predictions across allocations. The stronger earlier pooled methods remain important comparators.

In each of 96 receiving cells per dataset, both the molecular and receptor groups were removed from the permitted fit. Inside each training intersection we repeatedly held out both types of groups. We then differentiated a ranking loss through a kernel ridge solve. Three replicas and three feature panels produced 864 training records per dataset. These include an internal fit and auxiliary fits with real or reassigned signs from the opposite development study. Corrections therefore have different training resources from a purely internal baseline.

## Average performance over six allocations

| Panel and forecast | AUROC | Average precision | Within drug | Within protein |
|---|---:|---:|---:|---:|
| BindingDB reference | .712380 | .584716 | .659506 | .564520 |
| BindingDB signed-minus-reassigned mixture | .712204 | .584845 | .663305 | .565584 |
| BioSNAP reference | .846976 | .858329 | .821624 | .753632 |
| BioSNAP conditional, real signs | .847767 | .858585 | .824309 | .752869 |
| BioSNAP conditional, reassigned signs | .847645 | .858500 | .824232 | .752197 |

BindingDB contains 14,928 measured pairs with 5,640 positives. The 1.5-strength mixture gained .003799 within drug across all six allocations. Its paired allocation interval was +.000364 to +.007233. Overall AUROC changed by −.000176 [−.001097, +.000745]. BioSNAP has 9,766 pairs with 5,001 reports against sampled non-reports. Its 1.5-strength conditional correction gained .000791 AUROC in the mean and improved on all six allocations, with interval −.000561 to +.002142. Real signs exceeded the reassigned control by only .000122 in that comparison.

## After averaging scores for each pair

| Panel and forecast | AUROC | Average precision | Within drug | Within protein |
|---|---:|---:|---:|---:|
| BindingDB reference | .768491 | .617307 | .670419 | .553257 |
| BindingDB signed-minus-reassigned mixture | .768495 | .617382 | .669795 | .562254 |
| BioSNAP reference | .865270 | .886209 | .829655 | .754706 |
| BioSNAP conditional, real signs | .865892 | .886525 | .830314 | .752068 |

BindingDB within-drug change was −.000623 [−.004819, +.003573]. The within-protein estimate improved by .008997 [−.009889, +.027883]. BioSNAP within-drug change was +.000658 [−.004560, +.005876]. These pooled metrics answer a different question from means of the same statistics over separate train/test allocations. The splits reuse cases. Allocation intervals describe variation with the split. All 73 methods per panel were inspected on development data.

Use these results to motivate a fixed follow-up with matched control features and a prespecified score aggregation. No independent panel was used. See the [study plan](../../../studies/crossed/GATES.md), [job recipes](../../../studies/crossed/gate.json), [BindingDB allocations](bindingdb/seeds.tsv), [BioSNAP allocations](biosnap/seeds.tsv), [BindingDB pooled comparisons](bindingdb/pooled_contrasts.tsv) and [BioSNAP pooled comparisons](biosnap/pooled_contrasts.tsv).
