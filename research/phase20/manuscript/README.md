# Manuscript working plan

**Working question.** When can measured evidence from related proteins and from other compounds in an incoming library improve a human target list? The baseline task returns ten distinct eligible proteins per molecule. A separate pair score addresses activity among measured pairs. Neither a rank nor the presence of a protein in the catalogue implies measured activity.

## Proposed results sequence

1. **Define the decision.** Show the [six stages](../../../docs/architecture.md), historical training cutoffs, grouping, overlap guards, candidate budgets and the two target universes. Report exclusions, the numbers of modules that share a training source, and the units of uncertainty. Present fixed historical results and raw-molecule estimates in distinct tables.
2. **Establish a reproducible molecular baseline.** Follow the [raw reconstruction](../native/TECHNICAL_F.md) from molecular identity through each offered set to the delivered ten. Quantify first choices, all changed lists, rank positions, remaining precision differences and raw throughput. Compare the [full molecular kernel](../native/KERNEL_RESULTS.md) against the projected model on identical held roles. The new kernel uses more of the chemistry evidence. Its total gain cannot be credited to protein annotations.
3. **Locate the protein contribution.** Use role-excluded retraining, reassigned protein input and a separate assay-history control. Show nomination and ordering effects, including measured weak pairs. [Panel A](figures/distance.svg) shows the earlier posterior intervention by chemistry distance. It concerns active records at the correct target. It cannot stand in for a query-level unfamiliarity test. The [support analysis](../biology/README.md) also gives the weak-pair costs and the separate query-level comparison.
4. **Evaluate Joint Prediction.** Hold molecular evidence and target eligibility fixed. Use only other unlabelled queries from the same supplied collection. [Panel B](figures/libraries.svg) shows how communication changes with size and relatedness for one specific molecular build. Use the [full-support study](../joint/TANIMOTO_EVIDENCE.md) as a separate comparison. Include mixed libraries, irrelevant additions, duplicates, no contact, singletons, order reversal and concentration by study. Report both total library size and distinct eligible voters.
5. **Test transfer beyond familiar edges.** [Panel C](figures/double_exclusion.svg) contrasts models with both endpoint sets excluded. Show each dataset separately, with its own negatives, matched folds, conditional comparisons within endpoint and sensitivity to which pairs have measurements. Then consider unfamiliar proteins in competition with established targets. Separate held-only, mixed-catalogue and full reviewed inference.
6. **Choose what to return.** Present balanced versus selective membership with gross gains, displacements, measured weak counts and a protected prefix. Report [pharmacological response](../response/TRANSFER.md) on the same pairs as each comparator. Examine errors within a paper, endpoint or receptor. A mixed-endpoint improvement does not imply a calibrated affinity estimate. Include the [competition ledger](../competition/RECORD.md) as supplementary material, with the original definitions and missing evaluations.
7. **Prospective validation.** Freeze one executable per prespecified objective. Obtain external reproduction of the input guards, file checks and raw predictions. Plan single-compound and coherent-library evaluations on truly new molecules. Keep the reserved data closed until the final design has been approved.

## What would identify the source of improvement?

| Question | Hold constant | Change | Necessary companion |
|---|---|---|---|
| New reference data | Fitted method, dates of assessment, mask | Dated training bank | Hashes and overlap counts for each cutoff |
| Molecular method | Dates, queries, role split | Compressed versus full kernel | Additional nominees reaching the ten |
| Protein transfer | Chemistry, assays, fitting schedule | Aligned versus reassigned biological inputs | No-transfer fit, coverage, common offers |
| Library context | Same unlabelled receiver and single-query scores | Eligible peer set and message exchange | No-peer fallback and shuffled contacts |
| Objective | Same scores, targets and first three | Weak-evidence penalty | Gains, losses, rank shifts and measured-pair preference |
| Generalisation | Identical exclusions within each task | Pair scorer or candidate policy | Both held endpoints and strong established distractors |

## Two tests of generalisation

[Panel D](figures/alignment.svg) asks how [protein alignment](../joint/SIGNAL_EVIDENCE.md) contributes to the same molecular forecasts before and after full-library voting. Plot the paired interaction directly. The peer model is fixed and can use the protein prior throughout. The much smaller marginal contribution after voting motivates a full factorial refit.

[Panel E](figures/calendar.svg) compares [four training designs](../transfer/README.md) on the same supported 2025 queries. Include the loss in the original dense experiment and both fresh five-seed checks. A gain against reassignment alone is weaker evidence than a gain against both controls that persists in integrated retrieval.

## Rebuild the five panels

Use Python 3.11+ and the standard library in an LF checkout. From the repository root run

```sh
python -B research/phase20/manuscript/build.py path/to/new-figure-directory
python -B -m unittest research.phase20.manuscript.test_panels
```

Each SVG has a companion TSV. The script reads only the committed summaries and writes [SHA-256 digests](figures/hashes.json) for the ten outputs. Intervals describe the indicated grouped samples or repeated partitions. They do not include the uncertainty from development selection. For a submission, add the final raw-input reference flows, target-support distributions, stage losses and method-matched prospective results. None of these plots is a reserved evaluation.
