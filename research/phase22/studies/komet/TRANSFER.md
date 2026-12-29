# Does receptor support transfer across forecasting methods?

This retrospective F5 follow-up reuses the matched A and B protein omissions. The original AIGIS ordering comparison motivated this question. At the time this protocol was written, no matched Komet omissions had been fitted or reviewed. No new training is required. There is no independent evaluation.

## Fixed test and sensitivity controls

The primary contrast takes the two matched Komet means, each built from six reference banks and three starts. For each protein, assign the one preserving stronger support under the existing AIGIS similarity rule. Compare the other assignment for that same protein. The rule compares root mean square similarity over the eight nearest retained training receptors. Similarity combines alignment, domains and sequence in proportions .55, .30 and .15. Break exact support ties with the existing sequence hash, identically in both arms. Outcome labels, input frequency and compound features have no role in the choice.

The primary metric is mean within-protein concordance over all 422 mixed assessment proteins. Each protein receives equal weight. A report ranked above a sampled non-report counts as one and a tie as one half. Also report the change on the subgroup with different choices. Evaluate four additional questions.

1. Does Komet respond to its own similarity? Repeat the same eight-neighbour rule with the archived Komet protein kernel divided by the geometric mean of its two diagonal entries. This transparent normalisation uses no labels and differs from the centred decomposition inside the learner.
2. Does the effect persist when both rules agree? Evaluate proteins with nonzero gaps of the same sign separately. Include the cases where their signs conflict, following the AIGIS sign so the interpretation is fixed. Retain the previous AIGIS closest-protein difference of at least .05 as a sensitivity control.
3. Does calibration change the effect? Compare matched Komet raw mean, conservative score and transferred full correction. Include the single AIGIS specificity and ranking means and their full corrections at matched learner count. Include the two-objective AIGIS mean and full correction as higher-cost references. The same comparison pairs estimate the difference between effects on identical receiving proteins.
4. Does selecting the stronger assignment improve on simple alternatives? Include always A, always B, sequence hash and averaging both. Equal involvement of the two candidate banks in the last alternative costs more.

## Uncertainty and sensitivity

Use paired contributions grouped by protein and molecular connectivity for the all-protein contrasts. The targeted assignment diagnostic uses exactly the original 32,768 randomisations, preserving the number selecting A within strata of baseline AIGIS affinity and assessment panel size. The latter is a retrospective conditioning variable only. Keep ties, the number improved and harmed, the worst leave-one-protein change and the effect after omitting the five most favourable proteins. Significance is nominal. These are development interventions and a sampled non-report carries no assertion of experimental inactivity.

Also record full-panel AUROC, average precision and within-compound ordering. Compute precision and recall via each score's own original maximum-MCC validation rule and at common follow-up counts of 1,629 and 2,338, sharing a boundary tie proportionally. The counts allow retrospective opportunity comparisons. They cannot be selected from unknown future outcomes.
