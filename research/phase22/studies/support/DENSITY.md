# F5 · Contrast over all training-panel combinations

## Question

Does an explicitly learnt, bidirectional distribution of report locations improve report recovery for wholly omitted receptors? Compare it to a discriminative model with the identical molecular and receptor representations, capacity, starting states, reference masks and fitting schedule. An outcome is a database report versus a supplied sampled non-report. The missing entries of the Cartesian panel enter a normalising sum only. They have no assigned outcome. No conclusion about measured biochemical inactivity follows.

## Training and eligibility

Use the previously inspected BioSNAP held-protein development experiment. Use the exact 25 disjoint receptor blocks from the near-complete and neural-support studies. Only 19,375 training outcomes enter the remote job. The 775 rows assigned to a block are always absent when fitting all six models serving that block. Every model fits 18,600 rows. The two development panels have 2,768 validation and 5,340 assessment pairs and receive one margin per trained objective and start. No feature maps, loss terms, row normalisers or response-independent projections are fitted on the receiving panel. A query can use its own kernel values against the training landmarks. All dual coordinates come from identities in the actual fitting bank. An omitted receptor never acts as a landmark. Ligands may recur.

## Model

Construct two fixed, normalised bases over eligible training landmarks. A molecular coordinate uses the five chemical similarities. A receptor coordinate uses sequence alignment, domain, sequence, local and tetramer affinities together with two language representation affinities. The biological basis downweights training self-similarity to reduce identity memorisation. Log odds equal a fitted intercept plus two smoothed marginal biases and a rank-48 cross term. The cross term is the dot product of a ligand representation and receptor representation. Both are learned as regularised linear combinations of the respective landmark basis. Drop coordinates during training, with a shared draw for every occurrence of one entity in a step.

Fit the `direct` model to the supplied binary labels by cross-entropy. The `density` model adds 0.45 times the mean of two conditional negative log likelihoods on reported pairs. For each reported (d,t), one likelihood normalises over all eligible training targets at d. The second normalises over all eligible training ligands at t. The denominator includes the reported combination. Subtracting the log of the number of possible identities makes each relative likelihood zero at uniform scores and does not alter its gradient. Neither likelihood labels a previously missing row. Use full-batch AdamW for 128 steps per model and the original three starts for each objective. Save and reload each set of fitted weights and every scored margin. Comparison of the two objectives estimates the added effect of the conditional term within this model family, at a fixed optimisation schedule.

## Analysis specified before grading

The primary mechanistic comparison is `density_mean` versus `direct_mean` across the three starts. The primary six-call rule `dual_lower` takes, for each objective, the mean margin across starts minus one population standard deviation, then the minimum of those two estimates and the sigmoid. Evaluate direct means, lower estimates, the overall mean and minimum as controls. For direct comparison with the boosted-tree reference, use `transfer_lower` and `transfer_mean`, replacing the direct model's three starts by the earlier three conditional-ranking models on the same training rows. Keep all twelve predictions in a separate, larger complement `complete_lower` and `complete_mean`. The lower version uses the arithmetic mean of the two underlying six-model lower margins. No score changes after the exposure of assessment outcomes.

For secondary calibration use exactly 256 remaining training rows of the omitted block, selected by a fixed pseudorandom order after excluding every pair of the recipient receptor. No reference used to train the encoder can be used to fit this calibration. Record selected-candidate counts by fold and preserve the unadjusted scores. Fit a penalised logistic update and its uncertainty adjustment independently at fixed secondary policies. This calibration uses additional legal training outcomes, unlike the primary raw estimator.

Apply the same highest validation-MCC cutoff, including ties, to every arm. Report the Komet three-start historical point, historical AIGIS, the earlier matched and unequal-opportunity controls, and the new comparisons. Retain the 1,629-call diagnostic, the retrospective earliest prefix retrieving 1,540 reports, the other fixed workloads and the frequency and receptor subgroups. Retain the same 4,096 paired product resamples and cutoff sensitivity. The two matched diagnostics are descriptive. This repeatedly reviewed development experiment does not establish generalisation. The reserve and all deployed releases remain untouched.

## Training-only pilot

Checked three regularisation settings on seed 14711 using only the 19,375 training outcomes. Random seed 7701 selected 2,900 of the 18,600 eligible rows from the first block, retaining 1,955 eligible molecular and 1,199 receptor identities. Measure concordance on that block's 775 omitted training examples. These checks select regularisation for the main study. They are not unbiased performance estimates.

| Dropout | Squared-parameter penalty | Direct AUROC | Contrast AUROC |
| ---: | ---: | ---: | ---: |
| .20 | .36 | .718590 | .790423 |
| .35 | 4 | .704542 | .805210 |
| .30 | 16 | .696169 | .801407 |

Use the middle setting throughout. The lighter penalty nearly interpolated the fitting set. At the heaviest setting the ordinary discriminative arm lost further concordance and the contrast score did not improve. The fitted panel uses the larger, fixed 18,600-row bank. The smaller training audit cannot predict its effect or the validation-optimal decision boundary.
