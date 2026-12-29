# Separating regularization from averaging

The earlier synthetic intervention showed that an average of eight sequence-conditioned rotations beat a single unmodified catalogue-only exact interaction fit on BioSNAP. No individual rotation beat it. This follow-up reuses both exposed development panels and decides its comparisons after the earlier read. It is an exploratory study.

## Forecast arms

Keep the same roles, exposure features, labels and exclusion checks. Choose eight seeds per role, drawing 64 molecular landmark slots with replacement from the allowed distinct molecules. Use identical molecular draws for the following five arms.

1. The original catalogue representations.
2. Their deterministic projection onto the protected space within each rotatable group. Remove the component perpendicular to the fixed historical exposure columns and all six sequence panels. Groups without a valid two-dimensional residual subspace stay unchanged.
3. The sequence-conditioned quarter-turn, with exactly the basis, pairing and eight seeds of the earlier experiment.
4. The original sequence panels alone.
5. The sequence and catalogue panels together.

Keep original receptor landmarks and receiving coordinates. Compare the two deterministic catalogue arms on the earlier fixed molecular landmarks too. This separates one fit, molecular bootstrap averaging and the combined perturbation. Estimate the mean single-fit result and the score of the eight-forecast mean separately. Inspect the reduction of across-fit dispersion using the same receiving pairs.

The principal mechanistic contrast is BioSNAP AUROC for the exact mobile-row interaction model with combined perturbation versus the eight unmodified molecular bootstrap fits. The deterministic projection tests whether removing residual variation gives the same benefit. Check BindingDB and within-axis concordance, and report differences in both directions when applicable.

## A separate predictive model

Use all eligible historical records, including pairs outside the mobile subgraph. Project each input axis onto its leading 18 historical principal directions and divide by the root mean squared length of the projected source endpoints. With the same fitted transformation apply the coordinates to receiving endpoints. Fit a response model using an intercept, both coordinate vectors and all 324 products across axes. The matched additive model omits the products only.

Give one half of the loss to squared response error, one quarter to within-molecule positive-versus-other differences, and one quarter to within-receptor differences. Each mixed endpoint gets the same weight inside its axis. Give equal weight to every positive–other pair of this endpoint. Target a unit difference. Multiply by training sample size, add four times the squared coefficient norm excluding the intercept, and solve the resulting normal equations. A direct comparison against explicit pair expansion is mandatory on synthetic inputs. Missing BioSNAP reports remain sampled nonreports, not measured weak interactions.

The principal use test adds one quarter of the projected model’s mean interaction increment (response surface minus additive score) to the existing Phase XX neural reference. No component is fitted on the earlier reference forecasts. Secondary controls compare the other feature sets, full surface scores, a unit multiplier, exact cycle scores and the projection-specific change. Evaluate the same six repeated double exclusions with paired cluster uncertainty, whole-panel sensitivity and previously identified four-edge motifs. The same reused labels and development selection limit interpretation. Do not promote any model.
