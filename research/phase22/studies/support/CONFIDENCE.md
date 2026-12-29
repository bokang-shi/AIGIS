# F5 • How much confidence should an unfamiliar receptor receive?

## Motivation and scope

The inspected first attention study showed a sharp difference in the distribution of Komet calls. Below .15 historical receptor affinity it selected 8 of 1,384 pairs. In the stratum at or above .45 it selected 1,215 of 2,358. The reciprocal H policy already achieved greater precision and recall than Komet within that better supported stratum. This follow-up uses that observation. It is a retrospective development hypothesis. A new decision lock cannot turn these rows into an independent experiment.

## Continuous transfer score

Start with the existing H reciprocal six-bank classifier. Its outer omission is set by the historical second sequence allocation. Keep the historical first direction as a separate sensitivity. Also test the new neural mean and the boosted lower rule under their common 25-block omissions. Each receiver already has a score `p` between 0 and 1 and a defined set of legally available training proteins.

For each target, remove all receptors in its own outer block before extracting any evidence. The same historical affinity combines 55% normalised local alignment, 30% domain affinity and 15% sequence similarity. Let `r` be the maximum affinity among legally retained proteins. Set the fixed scale `a = .15`, the earlier low-support boundary. Define a continuous discount `v = r² / (r² + a²)`. The primary score is `p × v`. This is an ordering heuristic without a calibrated probability interpretation. It makes a conservative call harder where there is little biological support. No chemical pair is removed. The denominator remains all 5,340 assessment rows.

Control the shape of the discount with the root mean square of the eight nearest affinities, or by multiplying odds rather than score. Perturb the evidence using an earlier training protein instead of the actual receiver. Select it from the legal training pool using a fixed independent sequence hash and omit its self-match. This checks sensitivity to the recipient's biological identity. Since the pseudo-receptor distribution can differ, it does not constitute an exact randomisation test. Include the paired score with no discount.

## Outcomes

The primary comparison is `reciprocal_nearest` against Komet and unadjusted H reciprocal. Compare the identical rule on the first H direction, the neural and tree controls, and inspect the inherited affinity strata. Use the same whole validation roster to select the highest cutoff maximising Matthews correlation for each policy. Distinguish classifier metrics, fixed 1,629 calls, earliest 1,540 reports and within-entity concordance. Quantify how each biological stratum contributes to the precision and recall differences with Komet. Lock the new predictions and thresholds before the pinned, previously reviewed outcomes are attached. Report paired uncertainty when retaining and when reselecting the thresholds. A sampled non-report is not evidence of inactivity.
