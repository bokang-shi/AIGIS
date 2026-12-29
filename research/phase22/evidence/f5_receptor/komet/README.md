# What drives held-protein precision on BioSNAP?

AIGIS B found **208 additional reports with five additional sampled non-reports** at its original validation threshold relative to historical Komet. Better ordering explains why AIGIS could recover more reports. Returning more pairs conceals much of that advantage when the comparison is expressed as precision. The sign of the precision difference also depends on which receptor groups were withheld from training.

[Core results](../support/guardRepeatA/summary.tsv) · [Precision components](bankHistorical/effects.tsv) · [Choice of reference](route/public/metrics.tsv) · [Paired differences](route/public/pairs.tsv) · [Reproduction](../../../studies/komet/README.md)

This is a retrospective analysis of previously reviewed F5 development data. The same 5,340 pairs cover 2,578 reports and 2,762 sampled non-reports from 436 held proteins and 2,882 molecular connectivity groups. A sampled non-report does not establish inactivity. Historical Komet uses three starts on the full training reference. The AIGIS repeats use six eligible reference sets, two objectives and three starts, followed by 27 corrections. All methods in this comparison use the same official training pool, validation rows and assessment pairs. The fitting resources differ.

## Ranking and follow-up effort

Each method uses its own highest cutoff maximising Matthews correlation (MCC) on 2,768 validation pairs, retaining complete tied score blocks. Use the full correction repeat under both protein omission partitions B and A. The latter tests sensitivity to the assignment.

| Method | Predicted pairs | Reports | Precision | Recall | Ordering (pp) | Volume (pp) | Net precision (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Komet | 1,629 | 1,540 | .945365 | .597362 | — | — | — |
| B | 1,842 | 1,748 | .948969 | .678045 | +2.505 | −2.144 | +.360 |
| A | 1,998 | 1,844 | .922923 | .715283 | +2.366 | −4.610 | −2.244 |

To isolate the contribution from ordering, calculate the precision difference at each of the two observed call counts and take the mean. To isolate call volume, compare the two counts within each ordering and average those effects. Together these terms recover the net difference against Komet before rounding. They provide an arithmetic decomposition, without attributing any causal benefit to a particular feature.

* At 1,629 calls, B recovers 1,565 reports against 1,540 for Komet. At 1,842, B recovers 1,748 against 1,684. For A the corresponding gains are 20 reports at 1,629 calls and 70 at 1,998 calls.
* With cutoffs fixed, B gains 2.50 percentage points (pp) from ordering, with nominal 95% interval +.61 to +5.23 pp. Volume contributes −2.14 pp (−4.77 to −.74). Net precision remains uncertain at +.36 pp (−1.71 to +2.49). Recall increases by 8.07 pp (+4.53 to +12.54). Changing from A to B adds 2.60 pp of precision. Ordering contributes 1.01 pp and reduced volume 1.59 pp.
* Choosing the MCC thresholds again in every draw leaves the positive B ordering contribution intact (+.92 to +5.66 pp) but widens the net precision interval to −7.97 to +3.28 pp. The [cutoff inventory](bankHistorical/plateau.tsv) finds six B blocks within .001 validation MCC of the maximum. They span .94427–.94913 precision. Komet has seven, spanning .94537–.95006. These sensitivity ranges do not replace the original thresholds.
* Within B, changing the previous conservative score to the full correction adds .67 pp of precision. The point estimate of the symmetric ordering component for this specific comparison is zero. The improvement at the selected operating point therefore says little about better ranking.

The [component table](bankHistorical/effects.tsv) uses 4,096 paired bootstrap draws. Independently resample protein and molecular connectivity groups, multiply the sample weights and scale counts to 5,340. At either threshold, recount calls within every draw. Split a boundary tie proportionally for the common budget. This differs from the [fixed-budget check](route/intervals/fixed_work.tsv), which holds the absolute count constant across draws. Both analyses condition on previously fitted models.

## Can receptor evidence help choose the reference?

Before scoring the molecule, choose the omission partition that preserved stronger receptor support. Similarity combines alignment, domains and sequence in proportions .55, .30 and .15. The receiving protein remains absent from every candidate fit. No assessment outcomes, future assay counts or query frequency enter this choice.

The **primary single-choice rule** keeps B unless the best retained A similarity exceeds B's by at least .05. It switches 31 of 436 proteins and 374 pairs. Against fixed B it adds eight reports and one sampled non-report. Precision changes by −.03 pp (−.29 to +.09), recall by +.31 pp (−.55 to +1.20). This modest primary improvement is uncertain. At 1,629 calls it recovers 27 additional reports over Komet (−5.51 to +114.50).

| Reference policy | Reports / calls | Precision | Recall | AUROC | Mean within-protein concordance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed B | 1,748 / 1,842 | .94897 | .67804 | .92133 | .89982 |
| Use A only for clear B deficits | 1,756 / 1,851 | .94868 | .68115 | .92111 | .90316 |
| Hash assignment | 1,809 / 1,934 | .93537 | .70171 | .91498 | .89623 |
| Higher eight-neighbour support | 1,898 / 2,047 | .92721 | .73623 | .92508 | .90791 |
| Lower eight-neighbour support | 1,827 / 1,968 | .92835 | .70869 | .90650 | .89048 |
| Average both, larger computation | 1,963 / 2,136 | .91901 | .76144 | .92492 | .90248 |

The **direct support intervention** changes only which training reference supplies a prediction. For the closest receptor rule, hold both choices equal outside a maximum-similarity gap of .05. This leaves 803 pairs and 62 affected proteins. Among the 59 with both classes, the mean within-protein ordering advantage for higher support is +.04248 (+.00289 to +.08208). Half correction gives +.05065 and the previous score +.05770. The direction was motivated by [prior subgroup inspection](bankHistorical/receptor.tsv). These diagnostics are exploratory.

The eight-neighbour rule compares root mean square similarity over the closest eight retained receptors. Among all 422 proteins with both classes, higher support improves ordering by +.01743 (+.00420 to +.03065) over lower support and +.01168 (+.00177 to +.02159) over hash assignment. Against fixed B the ordering change is +.00809 (−.00144 to +.01763). Precision falls by 2.18 pp versus B, while recall rises by 5.82 pp. This supports a mechanism for choosing useful training references without settling which policy should be deployed.

## Influence and controls

Each protein with both reports and sampled non-reports contributes one concordance estimate, counting tied scores as one half. Intervals use paired first-order contributions grouped by both protein and molecular connectivity. Method selection uncertainty is excluded. For the eight-neighbour choice, 401 mixed proteins have nonzero support differences. Higher support improves 92 orderings, worsens 61 and ties 248. The mean difference across those 401 is +.01834. Removing the five most favourable yields +.01076.

A further [assignment control](route/random/assignment_null.tsv) preserves the number of assignments to A and B within strata of baseline receptor affinity and panel size. Shuffle which eligible proteins receive them, keeping the two candidate orderings intact. The eight-neighbour difference was matched or exceeded in 7 of 32,768 shuffles. The one-sided tail with a plus-one correction is .000244. For the gap rule it is .00540. These are nominal comparisons after earlier inspection. Neither the shuffles nor these development results establish performance on new cohorts.

[Conditional effects](route/public/assignment.tsv) · [Other comparators](route/random/comparators.tsv) · [Deletion sensitivity](route/random/influence.tsv) · [Threshold uncertainty](route/intervals/uncertainty.tsv) · [Matched report coverage](route/intervals/equal_reports.tsv)

## Equal numbers of decisions

The [reciprocal calibration follow-up](reciprocal/README.md) asks how many reports can be recovered at the same number of calls. At 1,629 calls the Support rule recovers 1,580 and the Tail rule 1,584 against 1,540 for historical Komet. Nominal paired intervals with molecule and target resampling support a gain over historical Komet. They leave the incremental difference from the six-bank AIGIS rule uncertain. Thresholded precision, recall and fixed-workload recovery answer different questions. The full panel holds out proteins, while only 99 pairs are also unfamiliar by compound connectivity in both training and validation.

In the [fixed-budget allocation analysis](opportunity/README.md), a floor of 52 calls on the 172 unseen-connectivity pairs gained 27 reports in this group while leaving the total unchanged at 1,580. Requiring the same floor of Komet gave 41 reports in the group against 48 for AIGIS, with a paired interval on that local difference spanning zero. The harder definition excludes validation connectivity as well. See the [workload figure](../../../manuscript/figures/f5_reciprocal/CAPTION.md) for the unadjusted allocation.

## Matched training

The [108-fit replication](matched/README.md) uses the same training references for both methods. With 18 uncalibrated base forecasts each, the AIGIS specificity model recovered 84 more reports and returned 116 fewer sampled non-reports. The paired intervals remain favourable for AP, AUROC and both conditional orderings. Differences at a fitted decision threshold are more sensitive to re-estimation. Keep this resource-matched comparison separate from the historical Komet row.

## Combined models

The [external-assisted follow-up](assisted/README.md) asks whether adding Komet predictions improves the correction. At equal input width the first combined rule gained five reports at the 1,629-call budget. The uncertainty interval crosses zero. Keep these results out of AIGIS-only counts.
