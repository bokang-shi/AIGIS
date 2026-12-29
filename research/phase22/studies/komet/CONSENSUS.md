# Can complementary AIGIS-only probabilities improve stability at the validation threshold?

This prospective rule within the retrospective F5 analysis follows the degree and reciprocal experiments. Those experiments used the same reviewed development roster. The choice of their components reflects earlier inspection. Only validation labels enter the new selection, and the nominal intervals cannot correct for previous research decisions.

## Fixed candidates

The original high-precision correction is the anchor. Use B full as primary, with an assignment A sensitivity. Each anchor supplies a prediction from its own six reference banks, two objectives and three starts, followed by 27 residual estimates. It has already been verified against the frozen data, target exclusions and earlier scores. The additional evidence is drawn from the reciprocal correction and [degree analysis](DEGREE.md). Each correction uses the same withheld receiver in both validation and application, with both the donor and receiver omitted from each underlying prediction and similarity extraction. The graph-only member drops the original margin fields. No Komet forecast enters any pool. Combining predictors increases evaluation cost.

For each anchor test four combinations. In each one the original anchor receives equal input weight with every listed companion.

- `paired` adds the all-record pairing correction.
- `dual` adds the all-record and distinct-molecule correction.
- `graph` adds the pairing correction and the standalone graph prediction.
- `rank` adds the pairing correction and the earlier reciprocal conditional ordering estimator.

Use four combinations of the input probabilities. The first is the arithmetic mean. The second averages log odds before returning to probability. The third subtracts half the population standard deviation of those log odds from their mean before returning to probability. The last takes the lowest of the supplied probabilities. The latter two are conservative rankings and are not expected to be calibrated probabilities. The anchor itself is included in selection. There are 17 candidates in each assignment.

## Selection before reading the new scores on the reviewed development records

For each candidate, choose the highest score threshold maximising validation Matthews correlation (MCC) with complete ties on 2,768 validation pairs. Never alter the threshold to meet a precision target. A candidate is eligible for selection if its validation recall and MCC are both at least the anchor’s and its validation Brier score is no higher.

Estimate precision stability by 1,024 shared validation-only crossed resamples of molecular connectivity and protein sequences, with seed 912,493. In each draw, re-estimate the maximum-MCC threshold on that draw using the same weighted whole-tie convention. Calculate precision on the drawn validation sample. Select the eligible candidate with highest tenth percentile of precision in these draws, breaking ties by higher validation MCC, lower Brier score, and finally the fixed candidate order. The anchor can win. Secondary alternatives use ordinary validation precision or MCC among the same eligible candidates. Repeat the selection for A and also transfer the chosen B formula unchanged to A with a new A validation-MCC threshold.

## Interpretation

Seal all scores, validation diagnostics and resulting decisions before inspecting any outcomes for this stage. Report the primary comparison to the prior anchor and historical Komet. Include the 1,629-, 1,842- and 2,338-call policies. If an alternative is attractive on the reviewed panel but fails validation selection, label it explicitly as exploratory. Keep the two assignment families separate. The analysis receives no new fit labels. It is a held-protein study of database reports and sampled non-reports. It does not prove biochemical selectivity.
