# F5 · Can broader legal reference coverage restore the precision advantage?

**The registered precision shortfall remains.** The near-complete matched design recovers more reported pairs than Komet at its validation-selected threshold and at equal workload. The especially favourable precision of the earlier unequal-opportunity D rule does not carry over. This study uses the 5,340 **already inspected** BioSNAP held-protein development pairs. There are 2,578 reports and 2,762 sampled non-reports. Recovery of a report measures agreement with this archive. Absence of a report does not establish biochemical inactivity.

## A direct control for training opportunity

Each query gets the same six legal reference banks. A bank omits all records for the query protein and its outer block. The largest contains 18,600 of 19,375 training pairs. Five inner omissions retain 14,880 pairs apiece. Thus each pair has access to one bank with 96% training coverage and five with 76.8%. The 25 outer blocks, six banks, two objectives and three seeds required 900 new fits. The D control lets 2,767 of the 2,768 validation pairs use only one bank while every assessment pair can use six. H gives both panels six banks at lower coverage. The new comparison limits both concerns, although changing block size also changes the composition of the training references.

The two main rules were specified before grading these scores. Each objective supplies 18 raw margins. `nested_lower` takes the lower of the two means after subtracting one within-objective population standard deviation, then applies a sigmoid. `lower_tail` ranks that result against sampled non-reports from other omitted training proteins in the same block. The smallest calibration sets contained 265 rows, at least 44 proteins and at least 199 non-reports. Outcome files remained separate during fitting, calibration and threshold selection.

## Results at the validation threshold

For each score, take the highest cutoff maximising the Matthews correlation coefficient (MCC) over 2,768 validation rows, including entire ties. Apply that fixed threshold to the 5,340 assessment rows. The reference values agree with the earlier F5 readout.

| Rule | Reports / calls | Precision | Recall | MCC | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Komet, three starts | 1,540 / 1,629 | .945365 | .597362 | .613342 | .873973 |
| Historical AIGIS | 1,973 / 2,148 | .918529 | .765322 | .715350 | .936671 |
| H, six matched banks | 1,795 / 1,905 | .942257 | .696276 | .684769 | .921718 |
| D, unequal opportunity | 1,790 / 1,872 | .956197 | .694337 | .696069 | .930887 |
| New primary, `nested_lower` | 2,050 / 2,297 | .892468 | .795190 | .712328 | .928119 |
| Primary calibration, `lower_tail` | 1,962 / 2,147 | .913833 | .761055 | .707366 | .926725 |
| Highest new precision, `mean_contrast` | 1,845 / 1,961 | .940847 | .715671 | .698344 | .924116 |

Compared with Komet, the primary trades 5.29 percentage points of precision for 19.78 points of recall, issuing 668 extra calls. Paired 95% intervals are −8.39 to −2.81 and +14.75 to +25.46 points with thresholds fixed. Refitting thresholds on resampled validation rows widens these to −9.46 to +1.13 and +9.10 to +28.60. `mean_contrast` is the most precise of 22 **new** settings after inspection. Its apparent gain over the primary cannot establish external generalisation. No newly fitted rule surpasses even the earlier matched H precision at this operating point.

## Equal workload and abstention

At a retrospective budget of 1,629 calls, `nested_lower` retrieves 1,586 reports, or .973603 precision. Compared with Komet the difference is +46 reports [2.80, 118.48] and +2.82 percentage points [0.17, 7.27]. The older A support score already found 1,594 at that budget. The eight-report shortfall gives no rationale to replace it. The equal-workload experiment orders the assessment scores and uses Komet’s realised call count. It is distinct from a threshold transferred from validation.

At 5% nominal error, a global class-conditional prediction set for `nested_lower` includes the true label in 94.94% of records and leaves 1,612 ambiguous. Stratifying by historical molecular exposure gives 95.22% coverage, with 1,881 ambiguous. Even then coverage for sampled non-reports is 94.57%. Calibration on predominantly familiar validation proteins gives no formal guarantee for held proteins. Prefer explicit workload curves to an assumption that uncertainty correction will deliver the required precision.

## How to inspect the evidence

* `DESIGN.md` records the prior plan. `blocks.tsv` gives calibration exclusions and minimum counts in every outer block. `calibration.tsv` separates omitted-training and validation performance.
* `metrics.tsv` contains all 30 rules, including eight anchors. `pairs.tsv` and `subgroups.tsv` contain paired ranking and subgroup summaries. `workload.tsv` retains score ties fractionally at a quota boundary.
* `uncertainty.tsv` and `fixed_work.tsv` use 4,096 paired crossed resamples of molecular connectivity and protein groups. Threshold-refit and fixed-threshold contrasts have separate rows. These are nominal percentile intervals, conditional on fitted models, without multiplicity adjustment.
* `coverage.tsv` reports exposure-stratified label coverage. `conformal.tsv` reports overall and selected label-set diagnostics. `manifest.json` binds the training receipt, score lock, study code and table digests. No example rows, labels or fitted weights are in this packet.
