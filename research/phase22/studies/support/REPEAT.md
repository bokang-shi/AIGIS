# Can the six-reference result survive a change of calibration allocation?

## Why repeat it

B with a full correction learned from score distributions reached 1,759 reports among 1,856 calls on previously reviewed BioSNAP development pairs. That stronger precision point appeared during inspection. The validation-selected half correction missed Komet’s precision by less than 0.04 percentage points and full correction did not transfer to the opposite A allocation. We therefore test the stability of this operating point by changing the omitted calibration subgroups and random starts. This follow-up is a development check. No new independent outcomes enter.

## Design specified before this repeat

Reuse the exact 29 score-distribution fields and conservative H offset, 2,560 fitting pairs per correction, 72 boosting steps and seven leaves. For each receiving group take 2,560 eligible examples from seven of the eight calibration subgroups in its own outer group. Every correction fit uses omitted predictions from six reference banks that never saw the calibration examples or queried receptor. Change the calibration grouping and the associated deterministic subsample by adding 100,003 times r to the original sequence hash seed 302221. Independently change all three boosting seeds by adding 100,003 times s. Vary r and s over 0, 1, 2 and 3. A change in s alone must leave all calibration examples identical. A change in r alone must keep all boosting settings identical. Group membership and sampled pairs use only the frozen training index and molecular or receptor identity. Each receiver has a unique assignment under every r.

Repeat in A and B with their original six reference banks. The cell (0, 0) must reproduce every earlier score-only residual bit for bit. The other 15 cells per direction supply 3,600 additional trained corrections in total. Each of the 3,840 fitted residual learners, including the 240 regenerated controls, must pass checkpoint reload.

## Decisions

Take the average of three residual margins in each of the 16 cells. The primary full-correction repeat adds the average residual over the nine cells with both new grouping and new learner seeds to the original B offset, before applying the sigmoid. Its secondary half correction repeats the historical validation selection. Include all corresponding A results, all 16 individual cells as sensitivity records, and separate averages over changing only grouping or only learner seeds. Include an unweighted mean over all 16 cells as an opportunity-rich engineering control. Score each rule by its own highest threshold maximising validation Matthews correlation, with no change to the official decision rule.

Tabulate the number of cells improving precision and recall jointly over Komet. Compare each direction and the one-axis averages. A single cell uses three correction learners per eligible receiver. The nine-cell average uses 27. Give crossed-group uncertainty for the averages using fixed and re-estimated validation cutoffs, and compare at 1,629 calls. Do not turn favourable individual cells into independent confirmations.
