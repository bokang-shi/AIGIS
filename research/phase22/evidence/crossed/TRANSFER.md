# Can supervision transfer between two unfamiliar panels?

BindingDB measures interaction activity. BioSNAP distinguishes reports and sampled non-reports. The labels differ in meaning. The new study learns an auxiliary geometry from the other development source. It retains the original six repeated 4 × 4 exclusions on the receiving task. The model sees **extra training resources**. These scores are not a matched comparison with a method restricted to the receiving training set.

## Auxiliary sources

The [exclusion script](../../studies/crossed/external22.py) checks every ordered molecule, sequence and cluster against the signed development inputs. It rejects an auxiliary drug cluster if any drug has unresolved connectivity, a shared full or largest-fragment connectivity, or a similarity above the specified limit. It rejects an auxiliary protein cluster if it contains a shared sequence or exceeds the protein threshold. These filters compare against the complete receiving roster before fitting. No receiving label or measured panel membership enters the cut. Cluster identifiers are local to each dataset.

| Auxiliary source | Original pairs | Distinct | Strict | Strict molecules | Strict proteins |
|---|---:|---:|---:|---:|---:|
| BioSNAP for BindingDB | 9,766 | 4,610 | 4,266 | 1,547 | 997 |
| BindingDB for BioSNAP | 14,928 | 6,287 | 6,110 | 3,529 | 695 |

The distinct condition cuts at .98 for each similarity. The strict condition uses .55 radius-two Morgan Tanimoto on the largest fragment and .60 cosine on binary amino-acid four-letter words. Values equal to the cut are excluded. Neither filter guarantees an unseen family. The [receipt](../../studies/crossed/auxiliary.json) includes the observed maxima.

## Selected policies

| Receiving panel and method | AUROC | AP | Within drug | Within protein |
|---|---:|---:|---:|---:|
| BindingDB · Phase XX reference | .712380 | .584716 | .659506 | .564520 |
| [Strict signed projection](transferX/bindingdb/summary.tsv) | .713222 | .586133 | .664002 | .573815 |
| [Distinct conditional residual less presence](transferY/bindingdb/summary.tsv) | .713311 | .585236 | .662809 | .564082 |
| Distinct conditional regression weighted within drug | .689125 | .569264 | .631197 | .584970 |
| BioSNAP · Phase XX reference | .846976 | .858329 | .821624 | .753632 |
| [Strict conditional regression weighted within drug](transferX/biosnap/summary.tsv) | .848471 | .858874 | .827044 | .753738 |
| [Distinct conditional regression weighted within drug](transferY/biosnap/summary.tsv) | .848675 | .859179 | .828473 | .751050 |

The signed projection is `augment_ax_signed_1.3`. It centres and normalises the external factors using the two axes in the current training intersection, then adds 1.3 times their dot product to the previous score. The conditional residual contrast is `augment_unexplained_0.5`. The within-drug regression rows use `augment_combined_drugwise_1.3`. Training emphasises ranking proteins for a drug. That name describes a loss, not the metric it ultimately improves.

- **BindingDB.** The strict projection improved all four displayed measures numerically. The paired AUROC change was +.000842 [−.003425, +.005109]. The within-protein increase was +.009295 [−.000054, +.018643]. The distinct conditional regression improved within-protein ordering by +.020450 [+.004752, +.036148] at a cost of .023254 pooled AUROC. Preserving the useful component separately is preferable to replacing the entire score.
- **BioSNAP.** The strict regression improved within-drug discrimination by +.005421 [+.001040, +.009801] and the pooled comparison by +.001495 [−.000484, +.003474]. The distinct regression gain within drug was +.006849 [+.002324, +.011374], positive on six of six allocations. It sacrificed .002582 within protein. The strict version is the better balance.
- **What the contrast establishes.** Signed factors on their own give only .544582 AUROC on BindingDB and .499791 on BioSNAP under the strict rule. The partner information is complementary to the existing prediction. The strong conditional regression changes the feature basis and the loss, so its whole gain cannot be attributed to external labels. The [follow-up design](../../studies/crossed/EXCHANGE.md) separates those contributions.

These are exploratory comparisons selected from 116 scores per source and exclusion policy. The 96 test rectangles reuse the same pairs. [Strict BindingDB](transferX/bindingdb/comparisons.tsv), [distinct BindingDB](transferY/bindingdb/comparisons.tsv), [strict BioSNAP](transferX/biosnap/comparisons.tsv) and [distinct BioSNAP](transferY/biosnap/comparisons.tsv) retain all six allocation differences and the paired two-axis uncertainty calculation through summaries and companion seed tables. The independent BindingDB evaluation remains closed.
