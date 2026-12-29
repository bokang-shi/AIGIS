# Measuring paired evidence beyond report density

## Scientific question

The current held-protein transfer model sees high chemical and protein similarity to a historical report. That match may reflect heavily sampled chemistry or a widely assayed protein family. Can the model distinguish a specific chemical–protein association from those two effects? This exploratory analysis uses the same, previously reviewed BioSNAP held-protein development roster. It uses AIGIS references and their training-only records. No Komet features, fitted states or prediction scores enter the new models.

## The pairing intervention

For a held ligand and protein and a legal training bank, let x be the query-to-record chemical similarity and z the corresponding protein similarity. Take the rows of the training bank in one outcome class at a time. Classes are reports and sampled non-reports. They are not measurements of activity and inactivity.

For n rows, the observed mass is the sum of x times z. Randomly reassigning these n receptor endpoints to the n ligand endpoints preserves each endpoint's degree within the class, with repeated pairs allowed. Under uniform reassignment, the expected mass is the product of the sums divided by n. Its variance is the product of the two sums of squared, centred similarities divided by n−1. The result follows by writing the inner product of the centred vectors and using the negative covariance of two draws without replacement. Compute this exactly and retain one seeded reassignment as a negative control. For a distinct-molecule intervention, drop every training row with the query connectivity before computing either the observed or expected mass.

Use the same frozen chemical similarities as the previous investigation, .54 for Morgan radius 2 and .115 for each of the four other views. Use protein weights .55 for alignment, .30 for domains and .15 for sequence. Evaluate broad to local smoothing by taking powers of the chemical and protein similarities. This changes how quickly evidence decays with distance. Exact molecule repeats do not receive special weight in the all-record analysis.

## Leakage controls

Retain the [reciprocal exclusions](RECIPROCAL.md). For a receiver in Aᵢ and Bⱼ and a donor in Aₗ and Bₖ, use only the training records outside Aᵢ ∪ Bₖ or those outside Aₗ ∪ Bⱼ, independently. Neither may contain the donor or receiving receptor. Apply the same reference to the corresponding receiver and donor. There are 25 distinct training banks. Each scored pair uses eight of them in 16 contexts. A separate calibration per receiving cell uses only the 16 off-axis donor cells. Roles, membership digests, exact query order and marginal dimensions are checked. No training or inference function observes any other query in that request as evidence.

## Assessment

Maintain the independent pre-assessment lock and [MCC tie policy](COVERAGE.md) used for all held-protein comparisons. Keep common budgets of 1,629, 1,842 and 2,338 calls separate. Also compare Brier score, log loss and reliability against the unmodified same-run reciprocal correction. These are measures for the reviewed report sampling scheme. Assessing them cannot establish calibration to experimental binding probabilities.

## Frozen treatments for this development round

The primary comparison is `dual` against `null`. Both retain the identical assigned AIGIS scores and four historical peak-support channels. Each includes both the all-record and distinct-molecule summaries. Only the new paired edges are reassigned in the control. This cannot isolate all biological evidence.

Within each class, reference and scope, define four power pairs (1,1), (4,4), (16,4), (4,16). Form the logarithm of one plus the expected and observed masses and the inverse hyperbolic sine of the centred mass divided by the square root of the randomisation variance plus .25. The fixed .25 prevents artificially large evidence from tiny tail dispersion. A seeded receptor permutation within each class preserves both marginal distributions exactly. For the distinct scope filter that permutation to the legal rows. Since it is independent of the filtering condition, the restriction is a uniform permutation of the smaller receptor list. Reuse it across power combinations. Pool the two banks symmetrically by mean and absolute difference. No query identifier or assessment outcome enters any predictor.

| Arm | Evidence beyond the 38 reciprocal fields |
|---|---|
| `reference` | No additional fields |
| `marginal` | Expected mass, all records |
| `observed` | Observed mass, all records |
| `paired`, `reassigned` | Expected, paired and normalised excess mass, all records with observed or reassigned edges |
| `distinct` | Same three summaries after excluding the receiving molecular connectivity |
| `dual`, `null` | Same three summaries in both scopes with observed or reassigned edges |
| `proper` | Dual fields, fitted with log loss plus twice the squared probability error |
| `graph` | Dual summaries alone, omitting all 38 original fields and the initial offset |

Every model uses three original reciprocal seeds and 96 rounds. The proper scoring objective has gradient (p−y)(1+4p(1−p)) with respect to the margin. Clip only the potentially negative additional Hessian term to zero and require curvature at least 10⁻⁹. Use identical development thresholds and budgets for the ten arms. Include three pooling checks. `consensus` averages the probabilities of reference, dual and proper. `dual_lower` and `proper_lower` average the corresponding 16 context logits, subtract one weighted population standard deviation and apply the sigmoid. Each context’s fixed weight remains proportional to its training calibration count, including during that dispersion calculation.

Keep the original reciprocal and B calibrations as additional sensitivity checks. Inspect both full-panel ranking and operating precision. A higher tuned threshold alone is not evidence of stronger calibrated ranking. The new nominal primary comparison is a mechanism test within an already reviewed panel. The search is exploratory and cannot create independent evidence.
