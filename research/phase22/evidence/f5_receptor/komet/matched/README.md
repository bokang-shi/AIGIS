# F5 • Matching Komet on the same held-protein references

**At the same number of base predictions, AIGIS recovered 84 more reports with 116 fewer sampled non-reports.** This is the B specificity mean against the B Komet mean, with no downstream calibration. It is a matched-resource development comparison. The historical full-training Komet score belongs to a separate comparison.

This study concerns the previously reviewed BioSNAP held-protein panel, with 2,578 reports and 2,762 sampled non-reports on 436 held proteins and 2,882 molecular connectivities. A sampled non-report does not establish inactivity. Each threshold maximises Matthews correlation (MCC) over the 2,768 validation records under the same whole-tie rule. All thresholds were sealed before reading this panel for the new comparisons.

[Protocol and replay](../../../../studies/komet/MATCHED.md) · [All 53 methods](public/summary.tsv) · [Equal training proof](checks/assignment.tsv) · [Paired effects](public/pairs.tsv) · [Threshold uncertainty](intervals/uncertainty.tsv) · [Equal budgets](intervals/fixed_work.tsv)

## What was matched

The 108 fresh Komet fits covered 35 matched reference sets and one full-training control, each with three starts. All 60 directed assignments agreed on ordered training indices and received records, with zero receiving-receptor overlap. An outer-only model used 14,848–16,221 training pairs. Each of the five additional omissions used 11,427–13,482. The same 25 crossed sets serve both directions. Ordinary A and B mean forecasts use six banks and three starts per objective. Each calibrated forecast also uses 27 corrections from matched, 2,560-row calibration samples.

- **Equal count.** Compare one AIGIS objective to Komet under the same assignment, pooling and correction rule. Both use 18 base forecasts for a six-bank mean or correction. The outer-only alternatives use three. The algorithms, features, fitting cost and hardware differ.
- **Declared comparison.** B both full against B Komet mean uses the same six training banks but 36 versus 18 base forecasts and 27 versus zero corrections. The full-correction Komet control uses an experimental transfer of the same correction procedure. It is not an author-supplied Komet configuration.
- **Historical comparison.** The full 19,375-row Komet model uses one bank and three starts. Its retained score and the new CPU re-fit are separate. Neither model was trained on a held assessment protein. Validation proteins generally occur in the original full training pool, although the omission design removes the assigned receptor before predicting those validation rows.

## Scoreboard at each model’s own validation-MCC threshold

The final column is the number of reports found after assigning exactly 1,629 slots by score. It answers a different question from the validation threshold.

| Method | Reports / calls | Precision | Recall | MCC | AUROC | AP | At 1,629 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical Komet | 1,540 / 1,629 | .945365 | .597362 | .613342 | .873973 | .893910 | 1,540 |
| Fresh full Komet | 1,552 / 1,647 | .942319 | .602017 | .614152 | .873692 | .893668 | 1,540 |
| B Komet mean | 1,746 / 1,974 | .884498 | .677269 | .615652 | .870825 | .891870 | 1,538 |
| B specificity mean | 1,830 / 1,942 | .942327 | .709853 | .695247 | .924949 | .933012 | 1,575 |
| B ranking mean | 1,799 / 1,906 | .943861 | .697828 | .687440 | .924457 | .932773 | 1,574 |
| B Komet full correction | 1,662 / 1,826 | .910186 | .644686 | .616576 | .866275 | .889495 | 1,535 |
| B specificity full correction | 1,766 / 1,866 | .946409 | .685027 | .679998 | .921446 | .930434 | 1,564 |
| B ranking full correction | 1,841 / 1,968 | .935467 | .714119 | .692091 | .921403 | .930682 | 1,570 |
| B both full correction | 1,748 / 1,842 | .948969 | .678045 | .677006 | .921326 | .930551 | 1,565 |
| A Komet mean | 1,624 / 1,791 | .906756 | .629946 | .602744 | .863778 | .883221 | 1,515 |
| A specificity mean | 1,817 / 1,971 | .921867 | .704810 | .672109 | .911108 | .921466 | 1,560 |
| A Komet full correction | 1,650 / 1,850 | .891892 | .640031 | .596091 | .854600 | .878020 | 1,509 |
| A specificity full correction | 1,864 / 2,034 | .916421 | .723041 | .680692 | .909103 | .920293 | 1,556 |

## What survives uncertainty

For the B specificity mean relative to the matched B Komet mean, the paired gains in AUROC, AP and MCC were +.05412 [.03529, .07296], +.04114 [.02346, .05882] and +.07960 [.04452, .11467]. Conditional ordering improved by +.06153 [.03790, .08516] within 422 mixed proteins and +.02938 [.00570, .05305] within 770 mixed molecular connectivities. These are paired influence intervals with both clustering axes.

The table below uses 4,096 common crossed resamples of protein sequence and molecular connectivity. The fixed thresholds refer to the sealed validation choices. Each equal-count row uses the Komet version with the same correction status.

| B comparison | Δ precision, fixed | Δ recall, fixed | Δ reports at 1,629 |
|---|---:|---:|---:|
| Specificity means | +.05783 [.03204, .09087] | +.03258 [−.00402, .07314] | +37 [−1.01, 126.02] |
| Specificity full corrections | +.03622 [.01484, .06293] | +.04034 [.00270, .08644] | +29 [−4.01, 125.68] |
| Ranking full corrections | +.02528 [.00312, .05158] | +.06943 [.03466, .11363] | +35 [1.56, 125.69] |
| Both full vs Komet mean, unequal counts | +.06447 [.03951, .09831] | +.00078 [−.04421, .04509] | +27 [−6.02, 124.61] |

Re-estimating the MCC threshold within each draw makes all four pairs’ precision and recall intervals span zero. Assignment also matters. Under A the specificity full correction gained +.02453 precision [−.00074, .05404] and +.08301 recall [.04800, .12533]. The most reliable claim is improved ordering. The precision claim depends on the operating point.

At the retrospective 1,540-report target, the ranking full correction required 1,595 calls and the matched Komet full correction 1,635, a difference of −40 [−177.58, −3.84]. This endpoint needs assessment labels to locate the stopping point. It is unsuitable as a deployment rule.

## Does stronger receptor support help another model?

[Prospective rule within this study](../../../../studies/komet/TRANSFER.md) · [Assignments](transfer/public/metrics.tsv) · [Contrasts](transfer/public/effects.tsv) · [Matched-count randomisation](transfer/public/randomisation.tsv)

The AIGIS support rule compares root mean square similarity to the eight closest retained receptors, weighting alignment, domain and sequence similarities .55, .30 and .15. For each protein, compare the assigned Komet mean from the better supported bank with the other assignment. The contrast uses 16,975 report versus sampled comparisons, weighted equally per mixed protein.

- Komet ordering rose from .830010 to .845812, a gain of +.015802 [.000553, .031050]. Among 401 affected mixed proteins, 90 improved, 56 declined and 255 tied. The conditional 32,768-shuffle upper-tail fraction was .00940. Omitting the five most favourable proteins left +.00712 across the remaining affected proteins.
- AIGIS both full rose from .890483 to .907908, +.017425 [.004197, .030653]. On the separate 59-protein nearest-support gap diagnostic, Komet gained +.068449 with 24 improvements and six declines. AIGIS gained +.042482 with 18 improvements and seven declines.
- Using both Komet means and averaging scores reached .85002 within-protein ordering. The role-selection effect concerns choosing one bank. Averaging both costs more. The contrast compares two retained support contexts and does not identify the causal effect of adding a new biological modality.

## Portability and limitations

Fresh full Komet used the same historical numerical recipe and three seeds on CPU. Across the 8,108 validation and assessment positions the mean-score Spearman correlation with the historical score was .997147 and Pearson correlation .989487. The historical and new means had 44 sign changes. Their decisions at their own cutoffs differed even though each recovered 1,540 reports at a fixed cost of 1,629. Floating-point and decomposition drift preclude a byte-replication claim.

These 95% intervals are nominal. They omit architecture selection, the earlier inspection of this development panel, multiplicity and variability from retraining. All study variants remain experimental. No independent reserved evaluation or production model was used.

[Drift with all seeds](portability_matched/drift.tsv) · [Threshold sensitivity](bankMatched/plateau.tsv) · [Ordering and volume](bankMatched/effects.tsv) · [Leave-group diagnostics](sensitivity/group_deletion.tsv) · [Matched report counts](intervals/equal_reports.tsv) · [Record manifest](manifest.json)
