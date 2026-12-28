# How much of measured selectivity follows the individual molecule?

**A strong active-over-weak score can persist after a different molecule supplies the predictions.** On a covered subset, the Original combined ten scores substantially higher than a substitute from a different chemical group. Uncertainty increases when shared donors connect the groups. The experiments do not establish that it reliably distinguishes close alternatives within one such group. A second, dated analysis of a separate historical model found much the same within-study pattern.

## What is being compared

For a molecule with at least one measured active and one measured weak target, compute the fraction of active–weak pairs ordered correctly. Give ties half credit, then average equally over eligible molecules or molecule–study–endpoint units. The labels stay on the original molecule. Replace its predicted ordering by that of another eligible molecule. Average over every eligible alternative with equal probability. Alternatives can have any pattern of recorded signs. None can belong to the focal molecule's connected component under raw connectivity, neutral identity and primary fingerprint aliases.

All alternatives must share the **entire approved measured receptor set**, including proteins without historical interaction coefficients. Only measured pairs on proteins with fitted coefficients enter the comparisons below. The controls condition on an observation pattern that would be unknown when screening fresh molecules. They assess specificity, not prospective retrieval. No replacement or case selection changes the original Independent predictions.

Two forms of scoring are kept separate. The direct interaction comes from a sparse molecular ridge model trained on measured historical signs after removing additive ligand and receptor effects. It can score any permitted molecule on a covered protein. No unmeasured cell enters as a historical sign or as a response in this comparison. The combined order is a delivered ten-protein list. Earlier positions rank higher and all absent proteins tie below the list. It inherits prior development-wide calibration. Neither statistic in the tables is MAP@10.

## Original development

Among 28,094 covered measurements, 5,448 later molecules have both signs. The direct score on all 5,448 is .704039. The strictest available **Original** control requires the same chemical group in addition to the full measured set. A weaker version requires only the same omitted model role and permits different groups. An exact common paper or endpoint is not established here.

| Method and control | Molecules | Chemistry groups | Own | Alternative | Difference with grouped 95% interval |
|---|---:|---:|---:|---:|---:|
| Direct, same group | 5,381 | 199 | .704520 | .702373 | +.002147 [−.000636, +.004929] |
| Direct, same role | 5,389 | 205 | .704556 | .676122 | +.028434 [−.020322, +.077191] |
| Combined list, same group | 5,381 | 199 | .845835 | .845291 | +.000544 [−.004625, +.005713] |
| Combined list, same role | 5,389 | 205 | .845878 | .820338 | +.025540 [−.007584, +.058665] |

On the 5,381 same-group matches, the direct advantage over a substitute was +.002724 under the restricted training perturbations. The real-minus-perturbed difference was −.000577 [−.002563, +.001409]. These perturbations preserve the entire measured graph and active totals per ligand and receptor, and only change eligible outcomes while also preserving receptor margins within selected publication and endpoint panels. There were 18 assignments. The much larger difference between .704039 and certain unrestricted training controls cannot be attributed to fine discrimination between these measured molecules.

### Same focal queries, different sources of replacement predictions

Exactly 2,288 queries in 50 chemistry groups permit both a same-group and an explicitly different-group donor under the same model role. Holding these queries fixed avoids interpreting differences in their composition as a chemical effect.

| Method | Own | Same group | Different group | Own minus different group, 95% interval |
|---|---:|---:|---:|---:|
| Direct interaction | .736706 | .735657 | .705892 | +.030814 [−.313966, +.375594] |
| Archived ten | .929159 | .928189 | .688435 | +.240724 [+.036012, +.445436] |
| Combined ten | .928067 | .927053 | .687759 | +.240308 [+.035797, +.444819] |

For the combined list the difference versus a same-group donor was +.001014 [−.007467, +.009495]. Versus a different-group donor the average gain was +.142266 when each group received equal weight, +.073519 after omitting the three most favourable groups, and at least +.136489 after omitting all units involving any one receptor. The analogous cross-group signal already appears in the archived ten. No incremental biological contribution from the combined layer is established. Different-group donors also have lower mean primary fingerprint similarity, .242 versus .476. Clustered intervals use the focal chemistry groups. Reuse of donors across groups and the small number of effective groups constrain generalisation.

**Sensitivity to shared donors.** The intervals in the table cluster by the focal molecule's chemistry group. Connecting all groups through shared donor opportunities joins the 50 focal groups and their additional source groups into 31 blocks. The largest contains 635 of the 2,288 focal queries. With this more conservative clustering the interval for the combined own-minus-different-group difference widens to [−.003673, +.484289], including zero. The difference remains +.136489 after omitting the most favourable connected block and +.057270 after omitting the three most favourable blocks. The archived ten has a corresponding interval [−.005578, +.487026]. Strong dependence limits the evidence for generalisation across groups.

## Raw held-role ensemble on all eligible measured targets

A separate no-refit check used the newly issued Independent and Joint lists for the 18,323 later queries. This comparison uses **all** eligible measured receptors, so it has 6,119 molecules with both signs, including cases dropped from the coefficient-limited study above. Across those molecules, mean concordance increased from .787326 Independent to .809454 Joint. The paired difference was +.022128, with a chemistry-group interval of [+.001126, +.043130].

Of those 6,119 molecules, 6,050 in 209 chemistry groups have another nonalias with the same chemical group and identical measured receptor set. There are 10,425 active–weak pairs on this common support. In the table, “own” is the difference between methods on their own issued orders. “Substitute” is the expected difference when both methods use the same randomly selected alternative molecule's orders instead. The last column subtracts the two differences, with a grouped 95% interval.

| Comparison on 6,050 molecules | Own | Substitute | Own minus substitute |
|---|---:|---:|---:|
| Joint minus Independent, equal average | +.022231 | +.026266 | −.004035 [−.008443, +.000374] |
| Joint minus Independent, selective | +.021850 | +.026430 | −.004580 [−.008775, −.000384] |
| Selective minus equal average, Independent | +.000997 | +.000839 | +.000157 [−.000605, +.000920] |
| Selective minus equal average, Joint | +.000616 | +.001004 | −.000388 [−.000968, +.000193] |

The base uses equal averaging. The selective variant penalises likely weak neighbours while preserving the first three positions. Displayed values are independently rounded. For the base comparison, using the nearest eligible alternative changed the final contrast to +.002194 [−.002601, +.006990]. A weaker match allowing any chemistry group within the omitted model role and the same measured set covered 6,059 molecules, giving −.002787 [−.008843, +.003268] after linking groups through shared donors.

The Joint advantage in measured concordance remains when a same-group substitute supplies the orders. These data do not show a further gain specific to the individual molecule. This is a post hoc check of fixed lists. The original Joint forecasts already used the library, so swapping orders cannot identify what would happen if the focal molecule were removed before prediction. Cohort reuse, correlated peers and multiple comparisons limit inference. This test makes no claim about new target admission or a prospective evaluation.

## Separate dated human development analysis

A new direct interaction fit used only screened C/P23 measurements dated through 2023 on the 1,593-protein supported axis. The measured training graph with variable exact-margin assignments retained 20,362 edges on 371 proteins. No 2024 or 2025 labels entered the fit. The approved windows lost five and 75 alerts, respectively. There were no additional cross-history raw or neutral identity, exact nonempty fingerprint collisions in five views, or nonempty scaffold overlaps. The model covered 11,487 of 25,979 approved active or weak pairs in 2024 and 9,266 of 24,056 in 2025.

Here every donor must share the **same publication, exact endpoint and full measured set**. Matching a paper and endpoint does not imply an identical experimental assay. Intervals cluster on study.

| Year | Matched mixed units / all covered mixed units | Studies | Own | Alternative | Difference with 95% interval |
|---|---:|---:|---:|---:|---:|
| 2024 | 605 / 612 | 18 | .783903 | .789782 | −.005880 [−.018244, +.006484] |
| 2025 | 676 / 679 | 22 | .787722 | .778606 | +.009116 [−.004533, +.022766] |

Only 15 and 11 of the respective matched units had no alternative at primary fingerprint similarity .5 or above. The complementary task of holding the receptor, publication and endpoint fixed while comparing two measured molecules yielded .504881 in 2024 and .517764 in 2025. Neither difference versus the restricted historical assignment control excluded zero. Only 14 and six study–endpoint–receptor-pair strata showed observed preference reversals across drugs, limiting a more direct selectivity test.

**Scope.** The identity checks are post hoc and confined to development. They do not establish equivalence, a prospective success rate or any ranking claim for proteins that lack measurements. Strong between-group recognition and weak individual discrimination can coexist. For evidence of fine selectivity, prioritise independently held series with enough opposing measurements under common assay conditions.

## Verification

The private readouts use the frozen orders and coefficients and contain no refits. SHA-256 receipts identify the exact assessments.

| Assessment | Receipt |
|---|---|
| Original measured terms | `1c21f63b40b9161c5a911636b421612f142e7b0b3e9b616aba70953f65c26f11` |
| Original orders | `d7e6c4969cab234b9a91a7649690efd3f984d1d2f563981522d58dd2c22a8e85` |
| Original donor substitution | `80f5b0cdcb1c84c877283157d632726bc3e73f32cd02f75f36bf55c41c7d6cfb` |
| Shared-donor dependence | `625004829488884edd402aa146c7aef5b5258a722bc4bce1561d3d602711a587` |
| Raw held-role ensemble input | `721626b084dc40d913a2c9cc1a11ab70ac99134116a67750ed73dcdb90f4b091` |
| Raw held-role ensemble substitution | `2733f126350c02d4637929f8023fe106006a9bbde67db47ec39169f7d0168922` |
| Dated measured terms | `fff2277023e4735100b5d7551f16cc959be853287d963b8d59af647de948108d` |
| Dated donor substitution | `fc18edcf4f10aa579527aa59131d0eba945af088ed268e93368d3d26819c99eb` |
