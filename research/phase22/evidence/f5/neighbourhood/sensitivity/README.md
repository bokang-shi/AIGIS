# Follow-up contrasts for matched receptor omissions

These analyses use the original locked scores and the same 5,340 inspected pairs. They were selected after seeing the subgroup and operating-point summaries. They carry no multiplicity adjustment and no independent replication claim.

## Does receptor affinity change the effect?

The primary contrast compares retaining close training neighbours with withholding them together. Comparing that contrast directly between affinity strata gives the following AUROC differences.

| Stratum | Pairs | Retain minus withhold | Difference from below .15 | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Below .15 | 1,384 | +.00403 | Reference | — |
| .15 to below .45 | 1,598 | +.04385 | +.03982 | +.00536 to +.07427 |
| .45 and higher | 2,358 | +.07080 | +.06677 | +.02172 to +.11181 |

The largest apparent contribution came where close support existed to remove. Average precision interaction intervals span zero across these affinity strata. In a different stratification, the difference in the average precision effect between ligands with 3–7 historical records and none was +.11915 [.03246, .20584]. The no-history group has just 180 pairs and a different prevalence. Eligibility and exposure match the primary score lock. Each direct interaction subtracts subgroup-weighted influence terms before summing by molecular connectivity and protein, retaining dependence across strata.

## Can a workload result depend only on molecular frequency?

**The advantage persists within frequency bins.** Under its usual validation-MCC threshold Komet calls 42, 221, 515 and 851 pairs in the four historical exposure bins. Matching these numbers within each bin, the A support score recovers 1,598 reports among 1,629 calls. Komet recovers 1,540. The resulting precision is .98097 versus .94537, an increase of 3.56 percentage points [0.88, 7.08]. Selected non-reports fall from 89 to 31. Compared with the same historical support score at a global quota of 1,629, the stratified point estimate adds only four reports. No superiority of stratification over a global quota is established.

The first uncertainty calculation maintains each bin’s original selection fraction, allowing molecular composition to change under resampling. This gives 58 additional reports [14.25, 114.17] on a 5,340-row scale. A sensitivity re-estimates Komet’s validation-MCC threshold, takes the induced application workload in every bin and matches that workload separately for each score. The corresponding interval is [12.92, 95.18]. Both policies use the application score distribution and serve as workload diagnostics.

A different policy matches validation call rates within bins and reapplies the resulting thresholds. Historical AIGIS retrieves 1,788 of 1,879 calls against Komet’s 1,533 of 1,613. After threshold refitting, the precision change of +0.12 percentage points is uncertain [−2.41, +2.71]. Recall rises by 9.89 points [4.65, 16.76] alongside additional calls. A different threshold policy cannot supersede the original MCC comparison.

## Resampling definitions

The 4,096 product draws independently resample molecular connectivity and protein groups across validation and assessment. Each observed row receives the product of its two group counts. Shared groups receive the same weights in both datasets. The model fits remain fixed. Thresholds are constant in `fixed_MCC` and `fixed_bin_thresholds`. Re-estimation uses the highest maximum-MCC validation threshold, discarding validation scores with zero resampled support. Per-bin validation quotas use fractional boundary ties. The two assessment workload diagnostics are `fixed_bin_fractions` and `varying_bin_calls`. Counts are normalised to 5,340 pairs per draw. `fraction_both` records the fraction of draws with higher precision and recall, and has no formal posterior interpretation.

`interactions.tsv` contains 10 paired subgroup contrasts. `policies.tsv` contains 270 paired estimates under six operating rules. Independent evaluations and production assets were unchanged.
