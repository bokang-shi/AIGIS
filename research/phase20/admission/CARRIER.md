# Shared historical molecules and target competition

## Registered test

This extends [the incidence plan](INCIDENCE.md). Input is one query with its 72 candidates, 204 upstream features, 16 direct summaries, one pair of entry and priority scores per nomination and its present top ten. Each candidate sees its own twelve nearest historical records, regardless of whether other targets retrieve the same records. Candidate lists and rank anchors come from the paired receiver on training examples. Test the learner against that matched provider and separately on the stronger registered dominance lists. Do not feed corrections to the registered lists back to training. The earlier 3,532 and the later overlap veto stay fixed.

Two seeds for each of five versions share the model shape, initialization, data order, nomination addresses, measured labels and optimizer. Candidate and evidence projections are learned. Each edge receives the sum over the other candidates retrieving the same record divided by their count to the power .75, plus their mean and maximum protein similarity and a signed mean. The pool is weighted by a learned per-edge score. A skip connection with the original learner and a gate over 18 input columns anchor the final rank. Separate heads forecast reporting, measured sign, and relative preferences. The rank objective uses the full positive denominator. Measured conditional contrasts use observed responses only. A missing report means no recorded event in this sample.

| Arm | Relationship |
|---|---|
| linked | Original edges and intrinsic similarities |
| rematched | Original edges, support-matched correspondences for the protein views |
| rewired | Edge exchange within degree, source and sign category, and historical breadth octave |
| isolated | No sharing or relationship messages, original per-receiver edges |
| exposure | Original edges without the categorical sign and source, or signed similarity, in this new layer |

For exchange, preserve the number of edges per candidate and their attached evidence including all five affinities, degree, category, breadth and rank. For each donor, preserve the degree and source/sign histogram. Never create two edges from a target to a donor. Exchanged connections can mix chemistry strengths within a donor. Report actual movement including how often the peer set changes. Duplicates, reversal and independent per-edge checks test grouping and leave-one-out arithmetic. The exposure arm tests the new information in the layer only. Historical scores and the 204 channels may already carry sign and protein evidence.

## Scope and interpretation

Primary mechanism comparisons use standalone rank, measured sign within query and observed coverage. The primary integration test keeps three top positions, uses reporting as the additional ranking score and gates unseen admissions by the existing active probability comparison used in the earlier neural study. Separately show ranking without admission, direct replacement and conditional contrasts. Examine active and weak changes, paired group uncertainty and sensitivity to the largest gains. The original development queries and inherited global calibration are unsuitable for a blind test. All reported results are exploratory. No changes to a public predictor.
