# Reciprocal calibration improves held-protein ordering

**At 1,629 calls, AIGIS Support recovered 1,580 reports and Tail recovered 1,584. Historical Komet recovered 1,540.** At their own maximum-MCC validation thresholds these AIGIS variants made many more calls, raising recall and lowering precision. The alternatives support a stronger ranking result. Neither resolves the original precision deficit under the threshold rule.

This is a retrospective, AIGIS-only study on the previously inspected BioSNAP F5 held-protein panel. It uses the original three-start Komet comparator. It is separate from Komet refits and any externally assisted forecasts. A report is a recorded interaction. A sampled non-report is unlabelled biologically. Neither precision nor abstention here measures biochemical inactivity.

[Method and fitted-score recovery](../../../../studies/komet/RECOVERY.md) · [Summary](public/summary.tsv) · [Paired effects](public/paired.tsv) · [Threshold and budget uncertainty](intervals/crossed.tsv) · [All 23 budgets](exposure/curves.tsv) · [Curve intervals](exposure/paired.tsv)

## Fixed opportunity

All comparisons use 5,340 pairs, 2,578 reports, 2,762 sampled non-reports, 436 held protein sequences and 2,882 molecule connectivity groups. An exact budget selects the highest scores on this panel with fractional boundary ties. Each table entry gives recovered reports followed by the paired difference against historical Komet and its nominal 95% interval.

| Method | 1,629 calls | 1,842 calls | 2,338 calls |
|---|---:|---:|---:|
| Historical Komet | 1,540 | 1,684 | 1,934 |
| AIGIS prior B full | 1,565 | 1,748 | 2,056 |
| AIGIS Support, primary | 1,580 · +40 [1.7, 126.7] | 1,753 · +69 [15.4, 165.8] | 2,084 · +150 [76.2, 201.7] |
| AIGIS Tail | 1,584 · +44 [2.6, 125.8] | 1,757 · +73 [17.4, 166.8] | 2,085 · +151 [77.1, 198.9] |

At 1,629 calls, Tail has precision 0.972376 and recall 0.614430. It returns 45 sampled non-reports against 89 from Komet. The paired gain against prior B full is +19 reports [−7.7, 30.6]. The first observation addresses an external baseline. The second quantifies uncertainty about the incremental improvement to AIGIS itself.

The three listed budgets were specified before reading these scores. The finer 5% grid and the 2,182-call point were explored afterwards. The wider curve shows little separation among the top few hundred predictions. At 3,204 calls, Tail returns 2,396 reports and Komet returns 2,224, a difference of 172 [96.4, 246.8]. Intervals use 4,096 paired bootstrap draws over the product of molecular connectivity and protein groups. Draws retain the same fraction of the resampled panel and count effects are scaled back to 5,340 pairs. These are nominal contrasts on one development split, with no correction for the number of models or budgets.

## One threshold per method

Fix the highest cutoff maximising Matthews correlation on the 2,768 validation rows. All tied scores stay together. Each cutoff is then applied unchanged. The two within-entity columns average concordance over 770 molecules or 422 proteins that each have both labels.

| Method | Reports / calls | Precision | Recall | MCC | AUROC | AP | Within molecule | Within protein |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Komet | 1,540 / 1,629 | .945365 | .597362 | .613342 | .873973 | .893910 | .858526 | .843602 |
| Prior B full | 1,748 / 1,842 | .948969 | .678045 | .677006 | .921326 | .930551 | .871346 | .899816 |
| Direct mean | 1,901 / 2,047 | .928676 | .737393 | .703547 | .928391 | .935550 | .879700 | .911185 |
| Scores | 1,932 / 2,087 | .925731 | .749418 | .710020 | .929137 | .935984 | .878805 | .914576 |
| Support | 2,006 / 2,206 | .909338 | .778123 | .716190 | .931444 | .937534 | .883979 | .913050 |
| Rank | 1,941 / 2,089 | .929153 | .752909 | .716068 | .930631 | .936718 | .883510 | .912328 |
| Tail | 1,996 / 2,182 | .914757 | .774244 | .718586 | .931517 | .938002 | .879419 | .913369 |

Tail’s cutoff is .4728293954 on its own score scale. Compared with Komet’s threshold of −.0143171148 on another scale, it recovers 456 additional reports and returns 97 additional sampled non-reports. The fixed-cutoff precision change is −.03061 [−.05708, −.00788]. Reselecting the cutoff in each paired validation draw widens that interval to [−.10518, +.02489]. The corresponding recall improvement remains +.17688 [+.06847, +.28426] under reselection. [Positive-call coverage](public/positive_coverage.tsv) varies the validation cutoff. [Selective coverage](public/selective_coverage.tsv) instead withholds low-confidence classifications of either sign, keeping the original rule.

## Why pairing helps and what remains unresolved

A receiving protein belongs to Aᵢ and Bⱼ. Take a calibration receptor in Aₗ and Bₖ with both indices different. Each forecast uses the two historical references that omitted Aᵢ or Bₖ and Aₗ or Bⱼ respectively. Both references excluded both receptor identities. Scores for the calibration row are therefore available in the reciprocal orientation. Fit on 11,427–13,482 eligible records per receiving cell, instead of 2,560 per prior B correction. Integrate over all 16 donor cells with weights proportional to those calibration counts. This reuses eight distinct historical references, 48 original base scores per pair and three correction starts per objective.

The simple uncorrected mean already improves ordering relative to prior B. That change matters because it limits what can be attributed to the new learners. Support adds residual features for chemically and biologically similar training evidence. Versus Scores, its AUROC improves by .00231 [−.00101, +.00562]. Against shuffled support assignments its gain is .00062 [−.00043, +.00167]. The shuffle leaves both marginals and the original biological signals intact. Neither comparison estimates the effect of removing all biology. Tail changes the non-report loss. Its AUROC difference from Support is +.000073 [−.000830, +.000976]. The data do not establish a unique winner among the new objectives.

Against prior B, the combined procedure has stronger evidence. Tail improves AUROC by .01019 [.00306, .01733], AP by .00745 [.00223, .01267], within-protein ordering by .01355 [.00352, .02359] and MCC by .04158 [.00981, .07335]. The within-molecule change of .00807 [−.01129, .02744] is uncertain. These paired intervals use first-order terms clustered on both entity axes. [Stratified estimates](public/subgroups.tsv) break down all receiver cells, prior compound support and receptor similarity.

## Exposure and cold-start audit

[Input overlap](exposure/overlap.tsv) · [Eligibility hashes](public/eligibility.tsv) · [Reference reuse](exposure/references.tsv) · [Cold subsets and fixed allocations](exposure/subsets.tsv)

All 436 assessment sequences are absent from the training and validation outcomes. None of the 5,338 distinct SMILES–sequence or 5,319 connectivity–sequence pairs occurs in either earlier part. All 400 calibration contexts exclude receiving receptors from the contributing fits. A calibration row's own two references also excluded that row's receptor. This control was checked against the historical files, with 12,800 individual support calculations recomputed.

The two reference banks share 5,881–8,215 training rows per context. Their union also contains 10,346–12,969 calibration records from *other* donor cells, so the training examples are dependent. The corrected scores are cross-fitted, with a single historical panel and partially shared training material. They do not give 400 independent replications. The full-data Komet comparator has seen receptors for 2,767 validation rows. The reciprocal AIGIS fits exclude each validation receptor. This is the same validation rule with different reference exposure. No publication date or source-paper identifiers are available to audit paper or calendar holdout. Unlabelled input features are available for the evaluation catalogue.

The protein holdout is predominantly familiar chemistry. Of 5,340 records, 5,160 have a training SMILES and 5,168 have a training connectivity key. Connectivity is the first 14 characters of the molecular InChIKey in this packet. Among the 172 rows with no training connectivity, Tail recovers 49/53 at its validation cutoff and Komet 34/39. Restricting both to 52 calls within those rows gives 49 and 41 respectively. The 1,629-call global lists instead allocate 21 and 39 slots there, recovering 20 and 34 reports. This is evidence of a nomination trade-off across the two groups.

Only 99 pairs, 55 connectivity groups and 66 held proteins have no earlier connectivity match in either training or validation. Of 60 reports there, Tail and Support each return 33/33 at their cutoffs and Komet 25/27. With 30 slots restricted to that subset, the figures are 30 and 28. But the global 1,629-slot lists recover 15, 16 and 25 respectively. This small retrospective subgroup is a reason to improve novel-compound allocation. It cannot substitute for a prospective double-cold evaluation. The same guard applies to the 61 rows on nonempty scaffolds absent from both earlier parts.
