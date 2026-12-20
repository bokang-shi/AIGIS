# Single-query pharmacology

After loading the stacked predictor, the historical molecular index and its witness model, call `predictor.with_local(forest_dir, solo_policy, policy="supported")`. The directory contains the seven fitted tree files for the chosen fold. The policy is an NPZ with the solo design column names and coefficient array. The default fold of -1 uses a final fit for a new molecule. For a grouped replay supply the matching integer fold, the held-group candidate predictions and the corresponding calibration and challenge models. The previous development set was used to choose the decision policies.

The historical model proposes 32 common Broad and General candidates and up to 14 more from ligand evidence. Seven local predictions on the first 32 describe response, reporting, activity, weak evidence, residual activity, cost and ordering. The model also uses training support and the original response margin on the 46 slots. It combines these with the fitted admission and ordering coefficients for columns 12 through 25 of the 32-column solo design. This step never applies the seven trees to the later molecular additions.

Use `both` for the direct two-channel correction. Use `order` to retain the unadjusted membership score. The `supported` rule reduces membership changes at poorly characterised targets. It scales changes by a sigmoid of historical ligand support and discounts responses weaker than the internal reference among 12 leading candidates. Ordering receives a separate correction. Pairwise dose comparisons and the optional final candidate challenge follow all three rules.

Fitted trees, coefficients, training references and development scores are separate private assets.
