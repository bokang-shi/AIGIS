# Joint estimation on the Original human catalogue

**Keep the negative admission result and the conditional diagnostic.** A model can distinguish active from measured weak outcomes within a withheld protein, yet fail to place that protein in a useful ten. The [coupled regression](TENSOR.md) provides an example. It uses historical observations and current protein annotations without the inherited Phase XV and XVI ranking maps. All comparisons are retrospective development measurements.

## Actual recovery at ten

The [held-role design](FAMILY_HOLDOUT.md) removes the relevant receptors, linked chemistry and papers from training. The primary family comparison pools the five smaller partitions. Here 189 held receptors from 107 represented family components had 4,404 recorded active pairs. There were also 3,631 measured weak pairs. The secondary protein-only omissions admit relatives and have 7,373 active and 5,318 weak pairs. No unreported outcome enters either count. The scoreable receptor requirement excluded four active and 25 weak pairs from the six-way diagnostic. The full comparison retains all measured outcomes, including these 29, when assessing collateral costs.

In each simulated role all 2,117 eligible proteins compete for ten places. The restricted diagnostic instead permits only omitted receptors to compete for ten. Columns show observed active / weak counts at ten. The last two columns are AP on positive molecule–role pairs using the submitted ranks. Full AP below refers to the ranks of the omitted actives only.

| Omission | Forecast | Full | Restricted | Full AP | Restricted AP |
|---|---|---:|---:|---:|---:|
| Family | Coupled biology | 8 / 1 | 326 / 393 | .000293 | .028702 |
| Family | Private fits projected afterwards | 1 / 3 | 323 / 388 | .000036 | .028576 |
| Family | Reassigned | 1 / 0 | 231 / 152 | .000025 | .015875 |
| Family | Whole sequence | 1 / 2 | 348 / 293 | .000063 | .029326 |
| Family | Cavity | 11 / 0 | 305 / 370 | .000424 | .026661 |
| Family | Matched random region | 1 / 1 | 341 / 337 | .000025 | .028491 |
| Protein | Coupled biology | 319 / 353 | 1,466 / 1,140 | .010991 | .093350 |
| Protein | Private fits projected afterwards | 297 / 350 | 1,525 / 1,164 | .009688 | .099111 |
| Protein | Reassigned | 47 / 44 | 572 / 281 | .001445 | .028782 |
| Protein | Whole sequence | 285 / 312 | 1,507 / 1,106 | .010204 | .090107 |
| Protein | Cavity | 307 / 325 | 1,385 / 1,127 | .010252 | .086145 |
| Protein | Matched random region | 264 / 342 | 1,420 / 1,135 | .008885 | .088437 |

The family result depends on a single receptor and chemical group. Of 11 cavity hits, ten are O60341 and one Q8N884. The random region reaches only Q6V1X1. Removing the largest contributor eliminates the +10 active difference, whether grouped by receptor, component or chemistry. Coupled biology reaches just two families, with seven of eight actives at O60341. The aggregate active advantage over private projection is +7 (group interval −6.73 to +20.73). The restricted AP difference is +.000125 (−.001403 to +.001653). The comparison with 24 matched recipient reassignments is more favorable at restricted depth, +.014825 (+.000181 to +.029469), but weak at full depth, +.000244 (−.000261 to +.000749). Identifications were read after forecasting from `legacy_adjudication.tsv`, matched by the master target column `t`, with SHA-256 `6ce4df3677dac0fbd06490491dc87e80b5202bbaea894fe91029cc4840f509ca`.

For protein-only omissions, coupling exceeds private projection by 22 held active returns (chemical-group interval +0.53 to +43.47) and three weak returns. The AP difference is +.001303 (+.000185 to +.002420). At least +17 active events remain after omitting any one receptor or group. However, the coupled result reaches just 29 proteins spanning six families. Restricted AP moves the other way, −.005761 (−.011396 to −.000127). Cavity versus random region gives +43 active at full budget (−2.66 to +88.66). These are paired descriptive intervals across numerous related exploratory contrasts.

For the separately registered large omission, family-wide coupled biology found 6 of 13,717 active and 3 of 9,443 weak pairs at full depth. The matching private method found 4 / 3. In the large protein-only role the corresponding recovered counts were 136 / 124 and 149 / 134 from 10,748 active and 7,756 weak opportunities.

## Costs and specificity

Across five repeated 18,323-query competitions against the private donor lists, adding coupled predictions in the family regime returns 13 additional measured active pairs and removes 363, with 39 weak additions and 291 weak removals. The change in all-target MAP is −.001366 (−.001976 to −.000755). In the protein regime, 361 active additions cost 696 losses and 435 weak additions replace 349 weak losses. MAP changes by −.001952 (−.002902 to −.001001). These are repeated deployments of the same query library. The incoming predictions include unmeasured-in-training receptors beyond the nominally omitted set. Gains therefore differ from the role-specific recoveries above.

On 135 withheld family-regime receptors with both measured signs, macro within-receptor preference of the conditional estimate is .624150 versus .500055 after rotating historical signs. The family-blocked difference is +.124095 (+.053006 to +.195184). It remains +.081983 (+.020254 to +.143713) when computed separately within receptor and chemical group. However, matched recipient reassignment retains .610620, giving an inconclusive +.013530 (−.016968 to +.044028). Cavity estimates reach .632160 versus matched random .617840, +.014320 (−.005328 to +.033968). Ligand-level response information can explain much of the observed preference without a correctly identified receptor.

With no synthetic omissions, the historical method reaches only .330195 on 14,631 positive queries among the eligible 18,323. Private projections attain .333412 and reassignment .331687. This is a separate standalone comparison. No submitted list changes.

## Evidence

- The pilot used a small explicit system to verify the matrix-free observed-sign and complete-exposure solvers. The signed full issuer `aTenRoles` ran 13 roles under release `cfefbc78c5ed2542`. Each worker checked restored model predictions, duplicated rows, singleton scoring and exact top-ten identities before issuing its receipt.
- The [reader](tensor_grade20.py) ran as `aTenRead` under `e921f83a43ba2b07`. The private receipt `results/admission/tensor_A/study/assessment.json` has SHA-256 `bf6cc945ce8f3e1036be903741c5482acf1447b5d076e3eb0fcf00057dbd5470`. It authenticates all 13 forecasts and eight tables, including per-receptor counts and complete measured displacement. Fitted coefficients and output packets occupy approximately 5 GiB on the compute service.
