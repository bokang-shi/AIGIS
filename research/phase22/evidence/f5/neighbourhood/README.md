# F5 • How much do close training proteins matter?

Keeping the nearest training receptor available increased AUROC by **.05151** against deliberately omitting close neighbours together. Ordinary random omissions almost matched the preserving design after averaging across assignments. The experiment supports a dependence on local receptor coverage. It gives little evidence of an advantage to engineering maximum coverage when several random models are already averaged.

## Equal training exposure

Each row below uses the same 19,375 records available for training. Every fit admits 15,500 records on a protein-disjoint subset. Within an assignment and fold the training exposure histogram is identical in the three conditions. The queried receptor is always excluded. Each of nine assignments uses five folds with two objectives and three starts, giving **270 fitted models**. Every model was saved, reloaded and its scored margins checked. The assessment comprises 5,340 previously reviewed development pairs with 2,578 reports, 2,882 molecular connectivity groups and 436 proteins absent from training.

| Omission design | Nearest omitted | Mean single-assignment AUROC | Ensemble AUROC | Average precision | Within molecule | Within protein |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Neighbours together | 85.16% | .86251 | .87794 | .89111 | .80654 | .86951 |
| Random | 21.13% | .91425 | .93031 | .93710 | .88482 | .91077 |
| Neighbours apart | 0.00% | .92251 | .92946 | .93712 | .87582 | .91153 |

The two within-group measures are macro concordance, using 770 molecular connectivity groups and 422 proteins with both classes. Nearest omission rates are pair-weighted averages across the three assignments. The single-assignment column averages three AUROCs. Remaining columns score the average margin across all three assignments and starts under both learning objectives.

| Apart minus together | Difference | Paired 95% interval |
| --- | ---: | ---: |
| AUROC | +.05151 | +.02846 to +.07457 |
| Average precision | +.04600 | +.02051 to +.07150 |
| Within molecule | +.06927 | +.04348 to +.09507 |
| Within protein | +.04202 | +.02527 to +.05877 |

The apart-minus-random AUROC difference was −.00085 [−.00481, +.00311]. Average precision changed by +.00002 [−.00315, +.00318]. Single-assignment AUROC was higher in all three apart runs than in the corresponding random run. Averaging the random assignments recovered much of what one omission lost. The assignment changes which other training examples remain available too. The results estimate the neighbourhood intervention as a whole.

## Which pairs depend on the neighbours?

| Nearest affinity to a training receptor | Pairs | Reports | Proteins | AUROC difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Below .15 | 1,384 | 390 | 155 | +.00403 | −.01649 to +.02455 |
| .15 to below .45 | 1,598 | 728 | 136 | +.04385 | +.01614 to +.07155 |
| .45 or higher | 2,358 | 1,460 | 145 | +.07080 | +.03057 to +.11103 |

In 2,478 pairs with 3–7 training records for the exact ligand, the apart-minus-together average precision difference was +.10311 [.04814, .15808]. The 180 pairs with no ligand records gave −.01604 [−.09153, +.05944]. These subgroup results are descriptive. Use a direct interaction contrast to test whether effects differ.

## Three operating questions

**Best validation Matthews correlation.** The prespecified conservative classifier `apart_lower` made 2,277 calls, retrieving 2,045 reports. Precision was .89811 and recall .79325. Komet retrieved 1,540 of 1,629 calls, with precision .94537 and recall .59736. The original precision deficit persists. The previous H reciprocal six-bank model retrieves 1,795 of 1,905 calls. D retains a separate opportunity mismatch between validation and assessment. Its higher precision does not resolve this matched comparison.

**Fixed workload.** With exactly 1,629 calls the same classifier retrieves 1,577 reports. That is 37 more than Komet [3.2, 120.3] or +2.27 precision points [.19, 7.38]. The historical A support score remains ahead at 1,594. Holding Komet’s application call counts fixed in each of four ligand-frequency bins instead gives 1,598 reports for A support and 1,583 for the new classifier. These are different workload policies.

**Calibration.** Matching Komet’s validation call rate within bins gives the historical AIGIS vector 1,788 reports among 1,879 calls. Applying the same rule to Komet gives 1,533 among 1,613. This exploratory rule matches the validation bin counts alone. At a .05 tolerance, the frequency-conditional class-set method retrieves 1,919 of 2,085 singleton report calls for the new classifier. Empirical coverage by true class was .95229 for reports and .93990 for non-reports. No finite-sample calibration guarantee follows. Non-reports have no requirement of measured inactivity.

## Reading the files

`METHODS.md` gives the matching and uncertainty conventions. `DESIGN.md` records the choices before grading. `design.tsv` reports realised omission rates. `metrics.tsv` and `paired.tsv` contain thresholded results and paired contrasts. `subgroups.tsv` and `subgroup_pairs.tsv` separate frequency and affinity. `workload.tsv` and `workload_pairs.tsv` cover fixed-work decisions and 4,096 shared product resamples. `conformal.tsv` and `coverage.tsv` give all class sets. `calibration.tsv` records the calibration and training-omission diagnostics. `manifest.json` binds the aggregate files to the underlying score lock and fitted run. The private operator files retain the models and pair-level scores. No production configuration was changed.
