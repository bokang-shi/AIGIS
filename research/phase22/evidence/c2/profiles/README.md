# C2 • Broad-reference molecular profiles and target admission

A conventional profile learner helped recover more reports from the **existing** offers on the reviewed 100 drugs. The proposed masked reconstruction and the larger integrated ranker did worse. The learner's advantage on this panel did not transfer to the unselected molecular development population. Keep this as an experimental result.

## Matched benchmark

This is the original ChEMBL 34 D core. PPB3 uses the matched seven-model retraining comparison. AIGIS uses that eligible source, with different supervised subsets, representation, training objectives and compute. All 1,270 application parents are excluded by molecular connectivity. This report grades only the previously reviewed 100 with 1,051 known reports in 85 scaffold groups. The 1,170-drug extension and all reserved comparisons remain closed. This benchmark's 8,336 historical targets include mixed ChEMBL records. It is distinct from the current human-protein catalogue.

| Configuration | First hits | Hit drugs at ten | Reports at ten | Mean recall | MAP@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPB3 matched | 51 | 82 | 234 | .47255 | .31849 | .60629 |
| Phase XVII and development-selected fallback | 49 | 82 | 244 | .48844 | .33014 | .60061 |
| Phase XX | 51 | 81 | 245 | .49177 | .33384 | .60715 |
| Prior reporting-breadth primary | 53 | 82 | 244 | .48844 | .33361 | .61894 |
| Masked blend, new primary | 50 | 82 | 244 | .48844 | .32237 | .59073 |
| Complete open, integration primary | 42 | 79 | 239 | .47694 | .30682 | .54172 |
| Ordinary admission, exploratory | 53 | 82 | 254 | .50856 | .33392 | .60702 |
| Conditioned admission, exploratory | 51 | 82 | 254 | .51469 | .32963 | .59673 |

Hit counts and retrieval of distinct drug–target associations have different denominators. Mean recall gives the same weight to each drug. AP@10 uses every known report for that drug in the denominator. MRR uses the reciprocal of the first hit in the ten, with zero for no hit.

**Admission.** Relative to PPB3, ordinary admission recovers 20 additional reports [7.45, 33.98] and increases mean recall by .03601 [.01095, .06653]. First-rank predictions are uniquely correct for six drugs and uniquely wrong for four. The paired difference of .02 [−.04124, +.08182] is uncertain. Relative to Phase XVII it adds 23 reports and displaces 13, giving +10 [2.02, 18.75]. Conditioned admission also retrieves 254, with mean recall +.04215 [.00871, .08178] relative to PPB3. It is the unmasked, ordinary branch and its class-conditioned counterpart that achieve these results.

**Selection.** Each outcome above was signed before the read of the 100, but these public cases had been studied before. Forty policies were compared against the same PPB3 predictions. The admission winners are post hoc. The primary masked blend loses one initial hit relative to PPB3, with paired change −.01 [−.06122, +.04167]. The complete open decision loses nine [−.15386, −.03030] on the fraction scale. The simultaneous 95% first-hit band across the screen adds and subtracts .10417. The ordinary admission estimate does not establish a first-hit advantage after search. The intervals on recovery are nominal and omit selection and refitting uncertainty. The earlier policy with 54 first hits belongs to a separate prior exploratory screen. It cannot be combined with the 254 retrieved reports to create a new score.

## Why transfer is hard

The new networks use an additional disjoint D subset of 77,808 profile examples, including all 38,904 eligible cases with five or more reports. They learn on 452,769 historical positive associations, using five molecular fingerprints, 6,673 supported targets and no probe or cross-fitted development labels. Five matched hypotheses each average three starts and three fixed snapshots. The earlier rankers, additional integrators and selector retain their own grouped development protocol. The 120 integrated learner fits include four candidate definitions, two weighting strategies, three starts and five model roles.

The 13,824 grouped D development cases contain 692 molecules with five or more reported targets. In contrast, 42 of the 100 drugs have at least five reports. Ordinary admission gains 12 correct leaders on the 692 broad profiles but loses 431 on 8,444 single-report molecules and 109 on 4,688 two-to-four-report molecules. Overall, it loses 528 leaders and 202 retrieved reports. On the 100 it gives 34 first hits among 42 broad cases versus PPB3’s 31. The 30 single-report drugs give seven versus eight. True breadth is unknown at inference. A proxy trained to predict broad reporting from chemistry has AUROC .83494 on D and .61371 on the 100. Widespread deployment of the alternative is not justified.

The original 64 offers cover 508 of 1,051 reports and have an oracle ceiling of 354 reports at ten. Appending eight masked proposals to the first 24 chemistry offers raises the report count from 361 to 395. Of the 34 reports in the added slots, 21 were entirely absent from the original 64. Keeping the full original 64 and adding these proposals would raise the oracle ceiling to 361. The complete model admits just one report outside the 64. The strongest admission policy in this study confines itself to the historical nominees. Better ordering and admission remain necessary to exploit the new proposals.

## Evidence

- `DESIGN.md` and `INTEGRATION.md` document the training exclusions, hypotheses and ranking rules.
- `metrics.tsv`, `paired.tsv`, `strata.tsv`, `topk.tsv` and `calibration.tsv` give the 100-drug comparisons and 6,000 shared scaffold resamples where applicable.
- `development.tsv`, `selection.tsv` and `prevalence.tsv` describe the four development roles and pre-application selection.
- `coverage.tsv`, `covered.tsv` and `ceilings.tsv` separate attainable reports from issued decisions.
- `manifest.json` binds the compact tables to the score lock, neural packet, model audit and assessment. The actual model files and individual predictions remain in private storage.
