# What transfers between two double-cold panels?

Changing which training pairs are connected had its largest effect when ranking compounds against **one fixed receptor** on BioSNAP. The advantage was much smaller on measured BindingDB responses. Yet the best of the two graph variants still trailed the neural comparator on BioSNAP, and adding graph scores failed to improve AUROC on either panel.

These are exploratory comparisons of existing development studies. The models were trained separately on each panel. The analysis tests how a method's sensitivity to a matched intervention changes between panels. It does not transfer fitted weights across databases.

## What changed

Both panels exclude the receiving drug and receptor identities and their clusters. BioSNAP counts 5,001 database reports against 4,765 sampled nonreports, whose true pharmacological status is unknown. BindingDB compares 5,640 higher with 9,288 lower measured responses. Molecules, proteins, sampling and outcomes all differ. A larger effect on BioSNAP cannot by itself identify which difference was responsible.

Within protein means ranking compounds for one receptor. Within drug means ranking receptors for one compound. The primary conditional summaries give one vote per mixed entity per rectangle. All primary metrics average 16 held rectangles, then six allocations of the same records. These are pair discrimination tasks over the available records.

| Intervention and metric | BindingDB effect | BioSNAP effect | Difference, BioSNAP minus BindingDB | Simultaneous 95% sensitivity |
|---|---:|---:|---:|---:|
| Static graph alignment, within protein | +.01375 | +.13909 | +.12534 | [.05133, .19935] |
| Relative graph alignment, within protein | +.00612 | +.16800 | **+.16188** | **[.09056, .23320]** |
| Relative graph alignment, within drug | +.02236 | +.09308 | +.07072 | [.00660, .13483] |
| Relative graph alignment, AUROC | +.02612 | +.08267 | +.05655 | [−.01763, .13074] |
| Retain graph signs, within protein | +.00816 | +.04124 | +.03307 | [−.02131, .08746] |
| Catalogue alignment alone, within protein | +.00168 | +.04187 | +.04019 | [.00092, .07945] |
| Catalogue alignment at fixed sequence, within protein | −.00029 | −.00110 | −.00081 | [−.03019, .02858] |

The last column uses the wider 50-comparison sensitivity described below. The graph comparison exchanges receptor endpoints within class, preserving all class degrees on both axes. The static version uses fixed similarity weights. The relative version also standardises descriptor similarity within each query. Retaining signs compares a two-layer graph to one merging both classes over the same occupied pairs. The receiving learner remains supervised in both cases.

The catalogue comparison assigns the six catalogue channels to their own receptor or averages predictions over 12 reassignments matched for training exposure and channel availability. Some high-degree receptors cannot move. These channels include regional protein language representations. Results with and without a separate six-channel sequence background give different answers. Their difference has not been tested as a formal interaction.

## What can the occupied addresses explain?

The BioSNAP relative graph reached .72715 concordance within protein. Merging the two sign layers retained .68591. The class-preserving exchange reached .55915. For BindingDB the corresponding values were .52130, .51314 and .51518. Subtracting the exchange from the merged graph gives +.12676 on BioSNAP and −.00204 on BindingDB. The difference, +.12880 [.00310, .25451], accounts arithmetically for much of the +.16188 gap. It compares two different graph constructions, including a change in access to signs. It cannot assign a causal percentage to reporting bias. The occupancy-only graph still learns from training outcomes.

The concentration of comparisons is different. Over the 96 rectangles BindingDB has 3,246 mixed-protein appearances and 250,081 opposite-class comparisons. BioSNAP has 5,873 and 28,677. Reweighting to give each pair equal weight inside a rectangle retains the within-protein difference for relative graph alignment at +.18470 [.06592, .30348]. For within drug the gap narrows to +.03545 [−.07547, .14637]. The repeated appearances and pair counts are dependent.

## Practical consequence

| Panel | Phase XX comparator AUROC | Relative graph | Comparator plus 0.25 × graph | Paired change, nominal 95% |
|---|---:|---:|---:|---:|
| BindingDB | .712380 | .531718 | .711341 | −.001039 [−.002282, .000204] |
| BioSNAP | .846976 | .806798 | .846972 | −.000004 [−.000339, .000331] |

The BioSNAP difference is effectively zero at this scale. All six fixed additions fell below their panel's reference AUROC using unrounded values. The graph, occupancy and product models used their original score scales. A common coefficient need not give the same effective weight. The extended product on BindingDB gained .00150 [−.00079, .00379] within drug while losing .00028 AUROC. This is a reason to evaluate supervised conditional corrections against a strong model with the same candidate rows before adopting one. No production change follows. [All six additions and standalone results](practical.tsv) include average precision, the paired intervals, the counts of positive effects across six allocations and a separate whole-panel sensitivity.

## Uncertainty and reproduction

The [30 principal contrasts](contrasts.tsv) cover ten interventions and three metrics. [Twenty pair-weighted sensitivities](pair_weighted.tsv) revisit both conditional metrics. The two product tests hold endpoint totals fixed during fitting and alter either the historical protein identity or the training signs. The two view additions combine sequence with functional evidence or a physical-network descriptor. All rows name the exact input methods and controls. Complete protocols are in the [graph report](../README.md) and the [product report](../exact/README.md).

Each panel effect comes from its own paired cluster interval. AUROC uses the largest of the drug, receptor and two-way cluster variance estimates. Conditional concordance uses contributions from both axes. Allocation influences are averaged on the same records before computing uncertainty. For each paired effect recover its standard error as the published interval width divided by 3.92. For a difference across panels, add and subtract `z × (SE_BioSNAP + SE_BindingDB)`, where `z = Φ⁻¹(1 − .05 / (4m))`. This combines two Bonferroni-adjusted marginal intervals without assuming independent panels. Use `m = 1` for one comparison, `30` for the principal family and `50` for the expanded family. The decomposition combines the same simultaneous bounds on the graph and sign contrasts by interval subtraction.

These approximate normal intervals condition on fitted scores. They omit training variability and selection across the wider programme. The cross-panel questions were chosen after earlier results were known. Whole-panel sensitivities first average scores over allocations for each record and can mix scales between fitted models.

From this directory run `python cross_panel22.py .. --out PATH_TO_EMPTY_DIRECTORY` with Python 3.11 and the standard library. The script checks 40 aggregate TSVs against two manifests, reconstructs all component means and effect directions, verifies common support and shared control scores, and emits a digest manifest. [Source digests](sources.json) · [Absolute scores](scores.tsv) · [Support](support.tsv) · [Decomposition](decomposition.tsv) · [Cross-panel occupancy gap](occupancy_gap.tsv) · [Output digests](manifest.json).
