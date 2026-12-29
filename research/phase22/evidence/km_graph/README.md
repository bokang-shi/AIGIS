# Double-cold graph transfer and the choice of measured pairs

The association between ligand and receptor identity mattered in both development panels. Changing **which pairs appeared in the training graph** cost .08267 AUROC on BioSNAP and .02612 on BindingDB with the relative similarity model. Preserving the exact occupied pairs and changing only their signs gave a much smaller effect on BioSNAP and no clear advantage on BindingDB. The two interventions address different questions.

The graph learner could distinguish BioSNAP reports from sampled nonreports, even when its graph omitted the signs on every training edge. Its performance on measured BindingDB classes was much weaker. Neither preselected graph addition improved the existing Phase XX anchor's primary AUROC. The useful finding is the separation between graph support, sign information and new ranking value.

[Study code and restore instructions](../../studies/km_graph/README.md) · [Methods and controls](../../studies/km_graph/TRANSFER.md) · [Coverage and manifests](manifest.json)

## Design and units

| Panel | Pairs | Positive | Other | Phase XX comparator | Question |
|---|---:|---:|---:|---|---|
| BindingDB | 14,928 | 5,640 | 9,288 | `in_classifier` | Higher versus lower measured response under the archived split |
| BioSNAP | 9,766 | 5,001 | 4,765 | `add_paired_avg` | Database report versus sampled nonreport |

These are the previously studied development sets. No reserved assessment was used. Each of six allocations has 16 held rectangles. For each rectangle the training set excludes both held cluster groups. Inner feature construction applies nine further double exclusions to the eligible records. Checks cover ligand and protein identities and both cluster identifiers. The graph arms in sections 1 and 2 use two starts, 96 boosting rounds and one held forecast per allocation per record. A confirmatory evaluation would require new data.

The main estimate averages the 16 rectangle metrics in each allocation and then averages the six results. Within-drug concordance gives equal weight to mixed drugs, scoring the fraction of positive-over-negative target comparisons they win. Within-protein concordance reverses the roles. A tie counts one half. The `pairs_drug` and `pairs_protein` fields give equal weight to individual opposite-class pairs. AUROC and average precision (AP) concern the candidate rows in an evaluation rectangle. These measures do not rank a full protein catalogue for each query.

A different sensitivity analysis averages the six cross-fitted scores for each record, then computes the metric on the entire set. A whole-panel ordering compares values from different models and can be sensitive to score offsets. The Phase XX reference of .712380 on BindingDB belongs to the rectangle convention. Its whole-panel AUROC is .76849. Neither is the score of a new method.

## 1. Rewire the training graph

The graph contains a layer per outcome class. Each intervention attempts to swap the receptor endpoints of two same-class records. The new pairs must be absent in both layers, and repeated raw addresses remain frozen. The procedure preserves every ligand and receptor degree by class, but changes table occupancy. Form both static and query-relative similarity kernels, calculate degree-adjusted direct evidence and walks, then refit each arm. The balanced objective mixes binary log loss with within-drug and within-receptor ordering. The primary separate graph comparison uses the static kernel. The relative kernel adds learned and biological views and a different similarity normalisation, so it bundles multiple changes.

| Panel and model | AUROC | AP | Within drug | Within protein | Whole AUROC |
|---|---:|---:|---:|---:|---:|
| BindingDB anchor | .71238 | .58472 | .65951 | .56452 | .76849 |
| Static graph | .53381 | .42753 | .53496 | .52327 | .57311 |
| Static exchange | .50343 | .41582 | .51091 | .50952 | .52348 |
| Relative graph | .53172 | .42859 | .53707 | .52130 | .55525 |
| Relative exchange | .50560 | .41272 | .51471 | .51518 | .53691 |
| BioSNAP anchor | .84698 | .85833 | .82162 | .75363 | .86527 |
| Static graph | .77133 | .78863 | .73629 | .69039 | .80396 |
| Static exchange | .72221 | .72867 | .69774 | .55130 | .74726 |
| Relative graph | .80680 | .82046 | .77683 | .72715 | .83517 |
| Relative exchange | .72413 | .74074 | .68375 | .55915 | .76488 |

The paired static-kernel AUROC effect is +.03038 [+.0074, +.0534] in BindingDB and +.04911 [+.0261, +.0721] in BioSNAP. The relative model gives +.02612 [+.0085, +.0437] and +.08267 [+.0585, +.1069]. On BioSNAP the effect also reaches +.09308 [+.0770, +.1091] within drug and +.16800 [+.1469, +.1891] within protein. On BindingDB these conditional effects are +.02236 [+.0023, +.0424] and +.00612 [−.0129, +.0251].

[BindingDB scores](rewire/bindingdb/summary.tsv) · [Paired effects](rewire/bindingdb/comparisons.tsv) · [Whole panel](rewire/bindingdb/whole.tsv) · [BioSNAP scores](rewire/biosnap/summary.tsv) · [Paired effects](rewire/biosnap/comparisons.tsv) · [Whole panel](rewire/biosnap/whole.tsv)

Outer-table turnover confirms that the exchange moved more than record positions. Among BindingDB training appearances, 98.11% of positive and 94.22% of other pairs were different after exchange. At the highest-degree receptors the rates were 92.83% and 83.51%. BioSNAP moved 92.51% of reports and 99.65% of sampled nonreports. At the largest receptors the figures were 66.97% and 99.30%. [BindingDB turnover](rewire/bindingdb/movement.tsv) and [BioSNAP turnover](rewire/biosnap/movement.tsv) use multiset overlap and include separate inner references.

## 2. Change signs and preserve the occupied table

The second study reproduces the relative model's two unaltered forecasts exactly. It changes training-graph signs while preserving every occupied drug–protein address. The unrestricted control shuffles signs across unfrozen records. Single-axis controls preserve the positive degree of each ligand or each receptor. In the two-axis controls every positive degree on both axes is fixed. The receiving model continues to learn from actual calibration outcomes. The occupancy-only model merges both graph layers. Its graph has no sign information, though its learner remains supervised.

| Aligned relative model minus control | BindingDB Δ AUROC [95%] | BioSNAP Δ AUROC [95%] |
|---|---:|---:|
| Occupancy-only graph | −.00009 [−.01868, .01850] | +.02005 [.01262, .02748] |
| Unrestricted shuffle | +.00735 [−.00931, .02401] | +.01911 [.01253, .02570] |
| Within ligand | +.00654 [−.00716, .02024] | +.01702 [.01255, .02149] |
| Within protein | +.00253 [−.01012, .01517] | +.01669 [.01085, .02253] |
| Mean of three random-cost solutions | −.00386 [−.00934, .00162] | +.00054 [−.00097, .00205] |
| Maximum feasible sign change | −.00267 [−.00825, .00292] | +.00282 [.00098, .00466] |

The primary two-axis comparator averages three scores from separately refitted feasible assignments, for six fitted starts in total. The aligned model has two starts. At equal starts each separate random-cost control loses .00191–.00229 AUROC on BioSNAP and varies from −.00032 to +.00451 relative to alignment on BindingDB. The alternative maximum-movement assignment has a different optimisation objective and is a stress test. It costs .01129 [.00540, .01717] within drug on BioSNAP. Whole-panel AUROC changes much less at +.00049 [−.00150, .00247]. None of the random-cost solutions is a uniform draw over feasible signs.

| Training references | Row appearances | Individually mobile | Maximum simultaneous changes | Random-cost changes, range | Immobile banks |
|---|---:|---:|---:|---:|---:|
| BindingDB outer | 806,112 | 148,136 | 43,462 | 29,040–29,248 | 0/96 |
| BindingDB inner | 3,224,448 | 230,748 | 90,608 | 60,286–60,780 | 0/864 |
| BioSNAP outer | 527,364 | 119,896 | 25,432 | 16,310–16,670 | 0/96 |
| BioSNAP inner | 2,109,456 | 33,140 | 17,600 | 10,366–10,808 | 96/864 |

The bank counts overlap. A record can belong to one legal cycle but moving it can prevent another change. The exact maximum therefore matters more for treatment strength than the number individually mobile. In BioSNAP fewer than 1% of the inner appearances can change together. Small effects in that comparison leave much of the original supervised evidence intact.

The occupancy-only model reached .78675 AUROC on BioSNAP and .53181 on BindingDB. Earlier registration patterns are highly predictive in a report-versus-nonreport task. Predicting a stronger response once a pair is already measured is a harder question for this model. Rewiring alone cannot isolate conditional response because it also changes graph occupancy. These controls do not establish a causal decomposition of the task or a complete biological ablation.

[BindingDB data](fixed/bindingdb/summary.tsv) · [Contrasts](fixed/bindingdb/comparisons.tsv) · [Sign mobility](fixed/bindingdb/mobility.tsv) · [BioSNAP data](fixed/biosnap/summary.tsv) · [Contrasts](fixed/biosnap/comparisons.tsv) · [Sign mobility](fixed/biosnap/mobility.tsv)

## 3. What can an additive explanation reconstruct?

For each scored rectangle, project the forecast onto an unconstrained sum of one value per observed compound and one per observed protein. This projection uses only scores and addresses. It observes the other candidate addresses in the rectangle. It is a transductive diagnostic. An edge outside every undirected cycle is necessarily reconstructed exactly. Consequently, most scores are structurally unable to show a residual. Receptor and ligand contributions on this graph need not reflect their true biological importance.

| Reference | Chemical share | Protein share | Pair share | AUROC, original | Additive projection | Original minus projection [95%] |
|---|---:|---:|---:|---:|---:|---:|
| BindingDB | 46.80% | 52.76% | 0.435% | .71238 | .71213 | +.00025 [−.00014, .00064] |
| BioSNAP | 45.24% | 53.16% | 1.595% | .84698 | .84500 | +.00198 [.00102, .00294] |

Each share describes the observed score variance. Only the following candidate appearances lie on an undirected cycle. BindingDB has 31,199 of 89,568 and BioSNAP 20,109 of 58,596. Removing one BioSNAP rectangle without both outcome classes leaves 20,087 eligible appearances for the cycle-specific discrimination analysis. Both cohorts have six appearances per original record before filtering.

On these eligible edges the BioSNAP anchor reaches .88617 AUROC against .87805 additively, a difference of +.00813 [.00324, .01301]. The pair residual alone scores .56472 [.54661, .58284]. For BindingDB the analogous difference is +.00065 [−.00094, .00224] and the residual alone reaches .51150 [.49989, .52311]. Replacing raw margins with midranks gives .56440 and .51361 for the residuals. The BindingDB midrank residual is above chance [.50369, .52353]. The increment above the additive projection remains uncertain at +.00093 [−.00075, .00261].

A duplicate check detected a maximum standardised difference of 1.48 × 10⁻⁸ on the BioSNAP anchor. Average duplicates before ranking, then give each record its original weight. The change concerns numerical consistency within a drug–receptor address. The headline forecasts remain unchanged.

[BindingDB projection](projection/bindingdb/variation.tsv) · [Effects](projection/bindingdb/paired.tsv) · [BioSNAP projection](projection/biosnap/variation.tsv) · [Effects](projection/biosnap/paired.tsv) · [Projection equations](../../studies/km_graph/PROJECTION.md)

## 4. Hold every ligand and receptor total fixed

Consider two ligands measured against the same two targets. Each ligand prefers a different target, and each target has exactly one positive. Reverse all four signs. The alternative preserves all four counts. For any score made solely by adding one compound value and one protein value, the mean difference between the observed and reversed configurations must be zero. A learner can exceed a tie only by assigning some value to a specific pairing. A classifier with strong AUROC can do poorly here.

This comparison runs on the **held** rectangles after prediction. The positive-minus-negative score difference is measured in within-rectangle standard deviations. Each simple alternating cycle contributes one such contrast. Average the margin across repeated discoveries of the same records and count each distinct cycle once. Positive contrasts earn one and ties one half. The earlier sign changes were training interventions, assessed across all forecasted pairs. They answer a different question.

| Held evidence | BindingDB | BioSNAP |
|---|---:|---:|
| Rectangles with any permissible reversal | 65/96 | 9/96 |
| Distinct eligible records | 1,040/14,928 | 58/9,766 |
| Eligible records over all allocations | 1,704/89,568 | 62/58,596 |
| Simultaneous maximum changes | 838 | 62 |
| Distinct ligands / proteins | 426 / 110 | 28 / 25 |
| Distinct cycles / appearances | 4,761 / 5,240 | 12 / 13 |
| Four / six / longer | 649 / 765 / 3,347 | 8 / 3 / 1 |
| Phase XX anchor, all cycles | .55009 | .91667 |
| Phase XX anchor, four only | .51618 | .87500 |
| Relative balanced graph, all cycles | .44234 | .91667 |

All 192 enumerations finished within their caps. One protein cluster participates in 3,345 of the 4,761 BindingDB cycles. Omitting it changes the static graph's concordance from .71204 to .447 and the anchor's from .55009 to .638. In BioSNAP the anchor's apparently strong .91667 means 11 correct contrasts out of only 12. The cycle count is a count of motifs with shared records. A binomial interval using thousands of independent trials would misstate the precision.

[BindingDB contrasts](conditioned/bindingdb/interactions.tsv) · [Leverage](concentration/bindingdb/exposures.tsv) · [By length](concentration/bindingdb/lengths.tsv) · [BioSNAP contrasts](conditioned/biosnap/interactions.tsv) · [Leverage](concentration/biosnap/exposures.tsv) · [By length](concentration/biosnap/lengths.tsv) · [Protocol](../../studies/km_graph/FIXED.md)

## 5. Could a practical additive model match the retrospective reconstruction?

Use only historical training entities. For each new compound and receptor, transfer how often similar entities were measured, how broadly they were assayed and their historical response rates. Each axis supplies one score. Their simple sum is the pair score. The held record's own frequency, target set and assay history are never inputs. This distinguishes a trainable prediction rule from the unconstrained reconstruction in section 3.

A separate landmark control uses features relative to at most 64 distinct historical reference points per axis. Form an interaction sketch by taking 512 products of random molecular and protein projections. In training remove arbitrary additive compound and receptor effects from every feature and outcome, fit the residuals with ridge regression and average the scores from three starts. The sketch's application to a new pair uses its original unprojected features. The term `exact` in these files describes the removal of additive effects. The product features themselves use random approximation.

| Panel and model | AUROC | AP | Within drug | Within protein |
|---|---:|---:|---:|---:|
| BindingDB exposure only | .57074 | .45937 | .57692 | .51416 |
| Exposure and historical response | .56278 | .45446 | .58376 | .52525 |
| Landmark sum | .54649 | .44518 | .56595 | .52640 |
| Landmark sum + interaction sketch | .55165 | .44554 | .57541 | .51811 |
| Interaction sketch alone | .52746 | .42509 | .52028 | .50011 |
| BioSNAP exposure only | .75043 | .76017 | .71616 | .60469 |
| Exposure and historical response | .75148 | .75876 | .72310 | .60805 |
| Landmark sum | .73591 | .74263 | .71387 | .61001 |
| Landmark sum + interaction sketch | .75067 | .76140 | .72497 | .64265 |
| Interaction sketch alone | .62759 | .64105 | .61486 | .59471 |

The practical history predictor trails the anchor by .14960 AUROC [.10713, .19208] in BindingDB and .09550 [.07547, .11554] in BioSNAP. It loses all six assignments in both. Adding historical response rates to the exposure measurements is inconclusive in both panels. These results address this particular history learner. Other additive predictors can make stronger use of historical information.

Adding the sketch to the landmark sum improves BioSNAP AUROC by .01476 [.00499, .02453], within-drug ranking by .01110 and within-protein ranking by .03264. The AUROC effect is positive in six of six assignments. Relative to the same combination with a globally permuted training outcome, it gains .02800 [.01855, .03744]. In BindingDB the gains over landmark and permuted alternatives are +.00516 [−.00999, .02032] and +.00864 [−.00452, .02181]. Adding one quarter of this interaction score directly to the anchor changes BindingDB by −.00027 [−.00093, .00039] and BioSNAP by −.00011 [−.00018, −.00004]. The useful new component at the weaker baseline has little incremental utility at the stronger one.

[Design](../../studies/km_graph/ADDITIVE.md) · [BindingDB scores](additive/bindingdb/summary.tsv) · [Paired effects](additive/bindingdb/comparisons.tsv) · [BioSNAP scores](additive/biosnap/summary.tsv) · [Paired effects](additive/biosnap/comparisons.tsv)

## 6. Can the apparent pair signal survive a stricter control?

The projected sketch prefers the observed arrangement in .84184 of all BindingDB cycles. Yet the earlier permutation of historical signs reaches .72737. The discrepancy warranted repeating the experiment with a much wider set of controls. In each outer bank, refit the same three sketches under 96 global label permutations, 24 random-cost solutions fixing every training endpoint total and one maximum feasible change. The repeated controls use a common outcome vector for all three projections. The earlier permutation used a separate one per projection.

| BindingDB scope and weighting | Projected sketch | Anchor | Global median | Fixed totals median | Global ≥ observed | Fixed totals ≥ observed |
|---|---:|---:|---:|---:|---:|---:|
| All 4,761 cycles | .84184 | .55009 | .47522 | .60418 | 1/96 | 3/24 |
| All, equal weight per edge | .56895 | .54434 | .49462 | .54474 | 10/96 | 8/24 |
| All, disjoint clusters | .48575 | .53554 | .49891 | .50911 | 54/96 | 16/24 |
| 649 four-edge cycles | .56857 | .51618 | .48382 | .55316 | 14/96 | 7/24 |
| Four, equal weight per edge | .48772 | .50843 | .49206 | .51741 | 50/96 | 18/24 |
| Four, disjoint clusters | .44956 | .52153 | .50411 | .47757 | 71/96 | 20/24 |

There are 859 distinct edges across the 649 shortest cycles. Equal edge weighting gives each edge one unit split among all motifs that include it. In the last row, each greedy subset includes motifs with no shared chemical or receptor cluster. The subsets had 31 to 35 motifs, median 33. Average their weights over 128 seeded orderings, then compute one result. The orderings describe sensitivity to which disjoint motifs are retained. They supply no additional evaluation records. Neither count in the last two columns is a calibrated probability.

A narrower finding survives on the ordinary rows. With the same sketches, the aligned AUROC is .52746 on BindingDB, above the largest of the 96 global (.52532) and 24 constrained (.52585) controls. BioSNAP gives .62759, above .51400 and .60897 respectively. Moving as many training signs as possible reduces these results to .50989 and .59202. This uses the full scored cohort and a different criterion. There is no corresponding robust advantage on the degree-conditioned shortest motifs. A pair model should be judged on both outcomes.

[Protocol](../../studies/km_graph/REPETITIONS.md) · [BindingDB weightings](repetitions/bindingdb/sensitivity.tsv) · [AUROC and AP](repetitions/bindingdb/means.tsv) · [BioSNAP weightings](repetitions/biosnap/sensitivity.tsv) · [AUROC and AP](repetitions/biosnap/means.tsv)

## Interpretation and next test

Retain graph support as a strong control for sampled nonreports. When attempting measured-response transfer, prioritise improvements on comparisons that hold each partner fixed and assess robustness to the concentration of a small number of informative series. A graph that distinguishes the existing panel from unobserved addresses can still miss the order of activities within the observed panel. The Phase XX reference remains the predictive comparator. A substantially larger shared assay panel with mixed outcomes at both axes would improve the ability to test pair specificity.

For rectangle averages, the paired influence contributions accumulate over repeated appearances of each underlying record. For AUROC and AP, the variance estimate is the largest of the chemical-cluster estimate, the protein-cluster estimate and their sum minus the joint-cluster estimate. Within-partner measures use the sum of two variances, one for grouped endpoint contributions and one for comparisons clustered by the opposite endpoint. For the whole-panel sensitivity, compute the same clustered estimates after averaging scores per record. These nominal 95% intervals condition on the fitted models and the development panel. They omit method selection and do not correct the many secondary contrasts. Cycle counts and the empirical training controls have separate dependence limitations described above. No model in this analysis is a production recommendation.

## Which differences survive a change of dataset?

The [matched comparison](panels/README.md) gives 50 retrospective contrasts with a conservative interval across both panels. Relative to degree-preserving rewiring, the BioSNAP graph contributes more to compound ranking within a protein than the BindingDB graph. A gap of +.16188 [.09056, .23320] remains positive under pair weighting. Both graph models remain weaker than the full historical anchors. Combining at the fixed quarter weight lost .000004 and .001039 AUROC on BioSNAP and BindingDB respectively. Use these controls for interpretation and keep deployment choices separate.

## Can graph scores correct the strongest predictor?

The [residual and product comparisons](exact/shrink/README.md) separate the interaction in a graph model from corrections applied to a stronger neural model. Within BindingDB protein panels, the quarter correction gains 0.004400 in the equal-panel readout across six allocations. The comparison weighted by available pairs remains inconclusive. Overall AUROC and ranking targets per compound decline. None of the 468 correction intervals exclude zero after simultaneous adjustment.
