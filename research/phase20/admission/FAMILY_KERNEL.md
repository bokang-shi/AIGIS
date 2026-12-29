# Predetermined historical transfer comparison

The [registered masks](FAMILY_HOLDOUT.md) give 2,108 exact mapped proteins with at least one Pfam term. Both protocols have 1,213, 179, 179, 179, 179 and 179 recipients. The first family partition is a single connected component, so its estimate is reported separately. **Primary replication is the remaining 895 proteins in 396 family components.** Pooled results and the sequence-only exclusion protocol are secondary. The held masks use no development responses.

## Predictors

Use the same approved signed historical structures in every arm. Center an equal-weight concatenation of a unit primary fingerprint and a unit signed three-center count sketch using the retained training set. Each alias group has total weight one. Fit multi-output ridge regression for an observed active and for any measured report. Subtract the smoothed historical active fraction times the report response to estimate conditional sign variation. Standardize each by the held query's leverage and the corresponding historical effective target sample count. A lack of measurement contributes no sign response. All later molecules are predicted independently. No retrospective native rankings are used.

For permitted donors, score their own targets directly. Every other mapped receptor receives a separate linear prediction of these standardized responses from donor receptors. Regress it on the donors using their protein Gram matrix with ridge 0.25. Bound amplification of low-information projections with a norm floor of 0.5. Leave the six unresolved proteins at their neutral zero in the 2,117-way competition. Never give the held recipients reserved places. The all-direct comparator has no recipient mechanism and admits only donors. Here the calibrated quantities are relative evidence, not probabilities.

The main biological matrix combines a centered whole-protein ESM relation at 65% with archived functional and pathway annotations at 35%. It uses no ligand, assay, target name or publication identifier. A measurement-exposure comparator transfers predicted reporting instead of predicted active signal. A conditional comparator transfers sign variation. Additional comparisons use sequence alone or augment the primary matrix with cavity-region ESM or the corresponding size-matched control regions. The sequence and structure evidence is modern. This is not a prospective reconstruction.

## Attribution

- Compare the correctly addressed recipient predictions with repeated row permutations among held recipients of similar annotation coverage, length and domain count. This holds fixed the candidate pool, all warm positions and all held score values, varying which recipient receives which score.
- Independently reassign donor biology within retained active- and weak-support bins and recompute the protein fit. Fit the chemistry only once because its inputs and supervised targets are unchanged.
- Compare active vs report transfer and the corresponding query-invariant recipient exposure assignment. Preserve both direct assay volume and sign controls. Report measured weak events and unreported predictions separately.
- Keep targeted shortlist scores, entire-catalogue scores, and supplied-measured-panel contrasts separate. Use response labels only after the assignment, training and prediction packets are committed.
