# Comparing the coupled estimates under equal chemical opportunity

Use the [registered interaction model](TENSOR.md). Each outer split learns its own 256-landmark map. Training observations are the exact intersection of the dated bank and screened primary measurement table after the approved omissions. Apply the historical identity weights and additional availability veto. No assessment outcome is accessible to this job. Compare all methods on the same held sets and landmarks. In particular, a ligand or protein from a prohibited publication is never used as a landmark.

## Estimates

Use a private regression for each observed protein and a coupled one under K = I + S. Use the centered biological matrix S, the global sequence-only matrix, and the two cavity-region matrices. Apply molecular centering and rescale the average training molecular squared norm to one. Measured response uses ridge 3 and a prior with effective size 8 at the mean active rate across the training bank. Whole-grid exposure uses ridge 16 and centers the known measurement indicator. The observed-pair predictor is obtained from the preconditioned system, the exposure predictor from the eigensystems of the two Gram matrices.

For unmeasured proteins, the coefficient predictor is S_HD (I + S_DD)^−1 times the donor coefficients. Transfer the centered rate prior with the same rule. Both private and coupled estimates use exactly these weights. This isolates information contributed by fitting a coupled model on the donors from the act of projecting to new proteins.

In the primary withheld competition, freeze the donor part to its private chemical ranking in every arm, and admit any unmeasured recipient at the same scoring scale. There are no reserved recipient positions, even when no held molecule enters a given list. Exclude ineligible donors from *training*, and retain all 2,117 addresses in competition. The supplied shortlist uses the registered held recipient set only. For the additional unpartitioned development comparison let the fitted model score every candidate including the known donors.

Divide molecular exposure by its root-mean-square variation under the retained training geometry, with a common floor at one quarter of the median donor scale. Apply the inverse hyperbolic sine to this standardized value and add the log of conditional activity, clipped to [.02, .98]. These estimates are relative ranking scores, not calibrated probabilities. Keep a direct observed-only chemical reference, and compare opportunity alone using the mean conditional rate, plus transported rate priors without molecular sign variation. All methods report sign on supplied measured cases separately.

## Controls

* Compare full coupling, private donor fits followed by identical projection, and a recipient-blind control that uses no new identities.
* Reassign the protein features among donors matched by bins of historical positive and weak support and feature availability. Retain the same chemistry profiles and the same recipient features. Separately, reassign the recipients 24 times within comparable annotation, structural availability and sequence-length ranges, preserving every score and admission count.
* For observed response, independently rotate signs within the same donor and historical weight. This preserves all observed addresses, weighted rates, and the complete reporting predictor. It removes the privileged relationship of the measured responses with the chemistry where both signs and enough observations exist.
* Compare molecular sign with occurrence, transport of mean receptor rates, and the signed-reordering control. Compare the coupled cavity contribution with the same-sized control region given equivalent availability. Do not select a specific family or target based on observed performance.

Score the original role forecasts in aggregate for partitions one to five with partition zero separate. Quote held active and held weak counts against the direct forecast, the net change in all measured active and weak counts when held identities compete, and conditional preference among measured recipients. Keep single-role and biochemical-class uncertainty visible. The supplied-panel comparisons and the unrestricted competition answer different questions.
