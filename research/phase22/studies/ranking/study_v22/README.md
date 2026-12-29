# Do aligned protein features improve the new receptor mixture?

Phase XXII · 29 December 2026 · Supplementary development controls

**We found no consistent advantage of alignment in this model.** Three matched refits tested the correct protein descriptors, the same descriptors reassigned to comparable receptors, and the removal of those descriptors. Each retains receptor identity, historical assay information and molecular features. This is a controlled test of four static feature blocks in one architecture. It leaves the biological information elsewhere in AIGIS intact.

## Outcomes

| Comparison | Unit count | Aligned | Reassigned | Removed | Aligned minus removed, nominal 95% interval |
|---|---:|---:|---:|---:|---:|
| Active versus weak on the same molecule | 6,119 molecules | .80477 | .81950 | .80029 | +.00448 [−.02983, .03878] |
| Different chemical groups on the same receptor | 311 receptors | .71516 | .71000 | .72087 | −.00572 [−.03032, .01889] |
| At least three groups per sign on that receptor | 98 receptors | .70092 | .70806 | .71249 | −.01157 [−.03438, .01124] |
| Opposite selectivity on the same receptor pair | 120 pairs | .70765 | .72651 | .68248 | +.02517 [−.03665, .08698] |

The first row is the primary comparison. Against reassignment the aligned difference was −.01474 [−.07342, .04395]. The earlier graph model's sign plus half its quantitative score achieved .83566. Aligned minus that comparator was −.03089 [−.10504, .04326]. The older strict specialist scored .81627. Statistical uncertainty remains substantial.

The cohort includes all 18,323 eligible later development molecules after the original identity veto. Of 31,224 unique measured outcomes, 18,125 are active and 13,099 weak. The primary score averages each molecule's concordance among its observed active–weak pairs. The 6,119 informative molecules contribute 10,753 comparisons. Within-query intervals use a sandwich estimate clustered by 246 chemical groups. Other rows use paired t intervals over receptors or receptor pairs. Ties receive half credit. Repeated receptors, shared ligands, the single training seed and prior exploration limit interpretation. See the [same-receptor analysis](../../../evidence/ranking_sign_controls/receptors.tsv) and [directional reversals](../../../evidence/ranking_sign_controls/direction.tsv).

## Fitting and controls

A local record fixed the programs, primary endpoint, comparators, seed 151298, epoch 15 and secondary actions before any of the three fits began. This was a previously explored development roster. The same-receptor and reversal breakdowns are additional diagnostics.

All fits used the same 934,782 historical components and 1,913,005 consolidated records, including 59,523 unsigned entries. The mixed-source bank is retrospective. The model uses three receptor-conditioned experts of width 64 and two additional preference losses. One compares measured targets within a molecule. The other compares molecules at a common receptor within the same training source. Neither penalty treats an unsigned association as a weak measurement. Reassignment permutes protein metadata, sequence, domain and regional features together within 24 strata ordered by historical report count. Removal suppresses those blocks and refits all remaining parameters.

For each refit the primary score is the C/P sign logit plus .40 times the quantitative channel. The within-query file identifies this as `contrast_*_primary`. The fixed-receptor file uses the shorter `contrast_*` label for the same score. The older `_joint` suffix denotes adding half a quantitative channel from a single-molecule model. It does not designate AIGIS Joint Prediction.

The originally recorded CPU reader failed to bind the new model class inside a decorated inference function. The preserved correction binds the intended model at that point and restores the original binding afterwards. We kept the original program hashes, strictly loaded the saved weights and recorded the correction separately. On 2,345,344 query–target addresses per model, mean absolute differences between CPU and archived accelerator outputs ranged from .01593 to .01678, with maximum .27557. These pass the internal numerical tolerances but do not imply identical rankings.

## Transfer to the archived ten

In the standalone combined branch, MAP@10 was .54545 aligned, .54869 reassigned and .54906 after removal. The aligned strict exchange preserved the leader and ten-target membership of each v14 list. We altered only eligible later positions and graded the complete original 21,856-row benchmark with earlier positions unchanged.

| Mode | Lists changed | Before | After | Active / weak change at three |
|---|---:|---:|---:|---:|
| Independent Prediction | 1,277 | .779861 | .779474 | −31 / −64 |
| Joint Prediction | 1,426 | .824970 | .824326 | −54 / −119 |

The exchange reduced weak returns but also lost actives in the first three. Retain the existing orders.

The [evidence record](../../../evidence/ranking_sign_controls/evidence.json) includes the initial lock and corrected loading receipts. [Matched fits](../../../evidence/ranking_sign_controls/fits.tsv), [measured contrasts](../../../evidence/ranking_sign_controls/measure.tsv) and [transfer effects](../../../evidence/ranking_sign_controls/transfer.tsv) give settings, digests and denominators. Run `python -B verify.py` in this directory to verify the public source and tables with standard Python. The private models and measurements remain separate. Neither production nor reserved evaluations changed.
