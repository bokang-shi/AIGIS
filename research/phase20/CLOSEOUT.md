# Phase XX research decisions

This is a development checkpoint. Preserve the six [architecture stages](../../docs/architecture.md) and the existing production configuration. The [software guide](README.md) describes the installation and supported model choices. The [manuscript plan](manuscript/README.md) identifies the experiments that could support a scientific claim.

## Four separate decisions

| Decision | Evidence | Recommended use |
|---|---|---|
| Independent Prediction on the fixed Original benchmark | .769205 to .770772 MAP@10 with the [combined order](ranking/README.md). The highest exploratory admission score is .771439. | Retain the combined order for comparison. Of the extra 128 net active pairs from the final admission change, 118 concern a single protein. |
| Joint Prediction on the fixed Original benchmark | .810010 to .811315 MAP@10 with [protected first-place selection](joint/FIXED_ORIGINAL.md). The ten targets stayed the same. | Compare matched supplied libraries. Retain the separate vote for dispersed libraries. |
| Ranking from raw structures | [Full kernel](native/KERNEL_RESULTS.md) .678226 Independent and .709592 Joint on 21,841 pooled queries. [Two-model average](joint/ENSEMBLE_EVIDENCE.md) .710494 Joint. | Pilot the kernel privately. Test the average when recovery anywhere in ten has priority. |
| Excluding weak returns | On 18,323 later queries the selective Joint average removed 297 net measured weak returns at a net cost of two active pairs. | [Select the objective](biology/README.md) before scoring. Protect the first three positions and display response evidence separately. |

The fixed Original benchmark has 21,856 queries and a historical calibration. Its larger scores cannot be carried over to the raw-input worker. [Reconstruction F](native/TECHNICAL_F.md) reduced the gap from ligand inputs and restored the training-time scope of comparison. [Isolated execution](native/HELD_H.md) improved operational stability. A [pairwise cycle](native/FIRST_CHOICE.md) illustrates the remaining numerical sensitivity. Exact agreement with every archived rank has not been achieved.

## Which findings merit another test?

- **Aligned proteins.** On 18,323 later raw queries, [aligned versus reassigned evidence](native/RECEPTOR_ABLATION.md) gained .004373 MAP@10 with a paired interval of [.000963, .007783]. It returned 202 more active and 114 more weak pairs. The contrast held the same receptor-local ligand history. The wider model also uses assay relationships. The [2025 study](transfer/README.md) shows why optimisation and repeated seeds matter.
- **Library information.** The [paired kernel comparison](joint/TANIMOTO_EVIDENCE.md) supports a gain on the supplied full collections. The gain varies with their size and relatedness. A [matched donor check](admission/QUERY_SPECIFICITY.md) suggests the method can recognise a chemical series without distinguishing all its members.
- **Joint attribution.** The [matched protein intervention](joint/SIGNAL_EVIDENCE.md) reduced the alignment effect from +.004373 Independent to −.000700 after full-library voting. The paired change was −.005073 [−.008716, −.001430]. The peer model remained fixed, so the comparison addresses the evidence supplied by the molecular scorer.
- **Both axes unseen.** [BindingDB](crossed/README.md) improved from .693958 to .712380 pooled AUROC, and within-drug ranking also improved. The conditional alternative is stronger within protein. BioSNAP reached .846976. Repeated development splits cannot establish superiority on a reserved challenge.
- **Measured response.** The [choice model](response/TRANSFER.md) scored .848434 on the mixed drug panels versus .835795 for Atlas pIC50. The paired interval includes zero. Endpoint-specific Atlas models remain strong. [The 23 historical deficits](competition/RECORD.md) now give 10 numerical advantages, one tie, 10 deficits and two unscored comparisons. Three favourable intervals exclude zero before adjustment for selection.
- **Coverage.** The 20,429-protein reviewed builds use their own model and masks. Simulated omissions supported transfer to relatives of measured targets. Genuine proteins with no previous direct evidence remain unresolved.

## Reproducing and staging

Run `python -B research/phase20/check_research.py` using the [verification environment](README.md#offline-verification). This checks the aggregate reports and software without the restricted model bank. For new inputs follow the [private kernel instructions](CANDIDATE.md) or use the [reviewed workflow](README.md#supported-operating-points). The kernel installations handle up to 512 rows in one collection. The [capacity check](joint/wide_checks.json) used repeated molecules. It does not measure accuracy on new library members.

Keep the [staging plan](STAGING.md) private until the installed model, objectives and data rights are reviewed. The current public demo uses synthetic examples. No experimental predictor has been released. Reserve any independent comparison for one fixed protocol with a controlled data cutoff, validation owner and explicit approval.
