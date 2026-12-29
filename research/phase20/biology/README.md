# Protein information, molecular distance and measured weak returns

**The largest gain from the aligned protein posterior came on chemistry distant from a historical active at the correct receptor.** The same intervention admitted additional weak interactions. Record both effects before choosing a screening policy.

## Where did biological information help?

Evaluate each molecule with the matching historical bank. The earlier and later cohorts contribute 3,518 and 18,323 eligible molecules after the overlap guard. Of these, 18,149 have at least one measured active target. For each reported interaction we calculate the maximum primary-fingerprint Tanimoto to a historical active for that target. Receptors without an active precedent have their own stratum. The stratum uses the target label after scoring, so a service cannot use this criterion to decide which predictions to issue.

| Comparison on the same population | Direct | Aligned | Paired change with 95% study interval |
|---|---:|---:|---:|
| All positive queries, MAP@10 | .642543 | .652460 | +.009917 [.00175, .01808] |
| Below .30, 5,266 active records, returned at ten | 1,168 | 1,572 | +7.67 pp [1.54, 13.81] |
| Below .30, 5,907 weak records, returned at ten | 707 | 999 | +4.94 pp [.88, 9.00] |
| Below .30, 3,402 queries with one active, MAP@10 | .169665 | .201532 | +.031867 [.000821, .062914] |

The last comparison spans 665 study groups and 377 proteins. For the 5,266 active records, 464 entered and 60 left. The net 404 accounts for most of the overall gain of 442 active returns. The aligned posterior also exceeds the support-matched reassignment (.641742 pooled MAP@10). The control retains historical activity, chemistry and receptor identity. This isolates correspondence with the protein representation in this prediction route. It does not remove every form of biological or assay information from AIGIS. With no prior active, the count of recovered actives stayed at 42 of 49. That small stratum is different from a strict held-protein experiment.

See the [study definition](SUPPORT.md), [record ledger](evidence/support/records.tsv) and [single-active ledger](evidence/support/single.tsv). The additive AP contribution and subgroup MAP have different denominators. A record can belong to several analyses. Never sum rows across stratification schemes.

## Is weak exclusion transferable?

| Fixed context | Intervention | MAP@10 before → after | Active change at ten | Weak change at ten |
|---|---|---:|---:|---:|
| Aligned posterior, pooled | Historical neighbours and consensus | .652460 → .652551 | −4 | −324 |
| Compressed correction, later | Same-molecule preference | .653781 → .653635 | 0 | −301 |
| Compressed Joint, later | Same-molecule preference on ranks | .702971 → .700244 | −182 | −755 |
| Compressed Joint, later | Separate nearest neighbours on ranks | .702971 → .702641 | −49 | −575 |
| Historical slate, pooled | Neighbour challenge | .771435 → .771186 | −31 | −494 |

All five protect the first three. In the second row, **77 active associations entered and 77 left**. Preference within measured mixed-sign cases increased from .790696 to .792739, a change of +.002043 [.000422, .003665]. The Joint ordering loses actives even with the same nominal penalty. Its rank spacing approximates an unavailable margin. Ask about the cost of false leads and missed targets before adopting the intervention. A weak interaction here is an observed assay label. Unmeasured interactions are a third category.

* [Historical analogue study](GATE.md) and [all policies](evidence/gate/ledger.tsv) describe the original screen. The optional [selective implementation](../selectivity.py) closes the shortlist boundary with a score bound. Its later held replay is in [the worker notes](../DIRECT.md).
* [Within-molecule comparisons](CONTRAST.md) include [gross movement](evidence/contrast/results.tsv) and [grouped changes](evidence/contrast/effects.tsv). A paired witness has both measurements for one historical molecule, which does not establish identical experimental conditions.
* [Fixed transfer](FIXED.md) and [slate results](evidence/fixed/ledger.tsv) use a separate 21,856-molecule population with inherited calibration. Keep that table separate from the 21,841 eligible direct forecasts.
* The [measured-only sign study](../admission/SEATING_RESULTS.md) preserves historical support under an independent family of controls. The [double-exclusion comparisons](../crossed/README.md) address unfamiliar proteins and compounds.

## Reproduction

Run `python -m unittest research.phase20.biology.test_tables` at the repository root to verify every public table against its receipt and recalculate the changes above. The Python and C++ files are archived research implementations. Repeating the private study requires the corresponding molecular banks, exact omitted-role forecasts, authenticated historical input receipts and earlier research environment. The archived private runner mounted them at `XX`, `XIX`, `WORK` and `SCR`. Run each proposal step in a new study directory, seal its order and only then run the corresponding reader. Reuse the recorded study identifiers only to read completed results. Neither this directory nor the checkout supplies those data.

All results are retrospective development comparisons. Intervals account for clustering within each analysis. They do not account for model selection across the programme.

## Selectivity on the full molecular kernel

After freezing the molecular and whole-library orders we evaluated the same weak-neighbour rule on 18,323 eligible later molecules. In each case the first three proteins stay fixed. Of the 18,323 queries, 14,631 contribute to MAP@10 and 6,119 have both measured active and weak interactions.

| Route | MAP@10 | Hit@1 | Recall@10 | Active at ten | Weak at ten | Active in / out | Weak in / out |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent Prediction, balanced | .671951 | .622514 | .796396 | 14,199 | 6,687 | — | — |
| Independent Prediction, selective | .671692 | .622514 | .794887 | 14,174 | 6,430 | 22 / 47 | 43 / 300 |
| Joint Prediction, balanced | .710858 | .666462 | .825778 | 14,687 | 7,109 | — | — |
| Joint Prediction, selective | .710807 | .666462 | .825412 | 14,679 | 6,813 | 17 / 25 | 42 / 338 |

The Joint selective policy reduces measured weak returns by 4.16% at a net cost of eight active pairs. It exchanges some correct targets. This matters when interpreting the small net loss. Mixed-pair preference is very similar (.796948 to .796919). The finding concerns the ten returned proteins. It does not imply a measured change in intrinsic affinity or individual assay reliability.

The [study plan](KERNEL_SELECTION.md), [decision code](kernel_selection20.py), [reader](kernel_selection_read20.py), [all interventions](evidence/kernel/results.tsv) and [paired effects](evidence/kernel/effects.tsv) define the retrospective analysis. The [installed algorithm](../selective_kernel.py) reproduced all 366,460 ranks across the two selective modes and four held roles in the [unlabelled replay](install_check.json). Independent Prediction used `marginal` and Joint Prediction used `spacing_risk`. Keep these results separate from the earlier projection study.

## Attribution after refitting the full kernel

The [seven fitted conditions](../native/RECEPTOR_ABLATION.md) answer the end-to-end protein question for the later molecular route. After removing transfer inputs before candidate selection, the local chemistry control reached .662520 MAP@10. Restoring all inputs gave .671951. The isolated protein comparison against reassignment gave +.004373 [.000963, .007783]. Restricting both lists after scoring to the same candidate identities retained +.004336. Recovery therefore changed mostly through order among available targets. A larger comparison against the unrefitted posterior cannot identify this effect.

Read the [distance and support analysis](../native/KERNEL_DISTANCE.md) alongside this contrast. Gains at low chemical similarity were concentrated on targets with many known ligands. The experiment does not establish retrieval on proteins with no historical active ligands. The independent direct worker and the fixed, previously calibrated Original rankings answer different questions.

## Can the two-model average keep its extra targets?

The [equal average](../joint/ENSEMBLE_EVIDENCE.md) combines the two distributions by protein identity before any library communication. We subsequently applied the same 1.6 weak-neighbour penalty as above to the supplied ten plus 38 molecular offers from the full kernel. The [protocol](ENSEMBLE.md) holds the first three fixed. Both models and the graph remained frozen. The [decision code](ensemble20.py) produced all variants without using the evaluation outcomes. A [separate reader](ensemble_read20.py) then scored the saved lists.

| Average on 18,323 later queries | MAP@10 | Active at ten | Weak at ten | Active in / out | Weak in / out |
|---|---:|---:|---:|---:|---:|
| Independent, balanced | .669128 | 14,264 | 6,655 | — | — |
| Independent, selective | .669017 | 14,256 | 6,397 | 29 / 37 | 52 / 310 |
| Joint, balanced | .711978 | 14,911 | 7,080 | — | — |
| Joint, selective | .711939 | 14,909 | 6,783 | 20 / 22 | 44 / 341 |

For Joint Prediction this gave −16.21 weak returns per 1,000 molecules [−27.75, −4.66] and −0.11 active per 1,000 [−1.14, +0.92]. The MAP change was −0.000039 [−0.000211, +0.000134]. Reversing the signal returned 34 more weak and 86 fewer active pairs than the unfiltered average. Restricting the intervention to newly introduced targets yielded .712039, with six additional active and 39 fewer weak returns. Treat that last variant as exploratory.

The selective average had 230 more active and 30 fewer weak pairs than the selective kernel. Its MAP difference of +0.001132 [−0.004171, +0.006436] remains uncertain. One large chemical group contributed strongly to the average's recovery gain. In [a separate matched analysis](../admission/QUERY_SPECIFICITY.md), another molecule in the same chemical group and exact measured receptor panel could supply the ordering without eliminating the Joint preference gain. Improved series-level recovery can coexist with weak individual specificity.

Inspect [all interventions](evidence/ensemble/results.tsv), [paired uncertainty](evidence/ensemble/effects.tsv), the [unlabelled held-role replay](ensemble_check.json) and the [private input checks](../joint/average_selection_checks.json). The installed reranker reproduced all 366,460 positions across the two modes. These data do not establish prospective performance.
