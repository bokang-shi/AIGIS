# Jointly estimating chemical recognition and protein transfer on observed pairs

## Experiment

The test concerns Independent Prediction on the Original human development axis. It is a statistical analysis of previously recorded human pair measurements. The ligand representation and protein sharing are estimated together. Existing [linear transfer](FAMILY_KERNEL.md) first fitted independent marginal responses and only afterwards regressed their estimates against the protein similarities. Here the protein relationships enter the sign loss itself. Targets without measurements obtain a prediction through the protein kernel.

Reuse the fixed [family and protein omissions](FAMILY_HOLDOUT.md) with all their alias, measurement and publication guards. Intersect the role's chemistry with the stricter [dated archive](HISTORY_REGISTER.md) and match ligand and protein addresses explicitly before selecting sign. No temporal evaluation is claimed. The biological matrices use modern annotations. The unpartitioned comparison uses the same dated source intersection, with the earlier assessment rows and the later alias outside the scope.

Choose random landmark molecules uniformly over the remaining donor aliases, independently of sign. Use a Nyström map of their five-view fingerprint Tanimoto kernel with twice the primary weight and a .02 diagonal correction. Center the map using retained training chemistry under inverse historical alias weights. Reproduce the kernel against a bit-level reference on a predetermined slab of landmark and query cells. No native shortlist, development observations, contemporaneous frequencies or transductive peers enter any estimate.

## Response model

Let X be centered ligand features and B the receptor coefficients. For each protein t compute its Gram matrix G_t using measured cells only, weighting each historical molecule by the reciprocal number of its retained alias records. Center signed responses at the receptor's smoothed active fraction. A separate, profile-independent prior transports those fractions. Estimate a cross-protein predictor under the objective

    sum_measured w_i (y_it - b_t - x_i B_t)^2 + lambda trace(B K^-1 B')

Here K is identity plus the centered protein kernel. The corresponding normal equations couple all measured proteins. A block Cholesky factorization of G_t plus a common ridge preconditions the conjugate gradient solve. Enforce convergence in the original equations. Compare against an explicit joint solve on a small synthetic example, independent output order and exact withheld identity guards. Estimate a separate occurrence response over the full ligand–protein grid. A missing measurement has no term in the sign objective.

## Controls and endpoints

Measure sign ordering on supplied active versus measured weak pairs, including within protein. Also measure actual admission at ten in restricted and full catalogue competition, including weak returns and observed active displacement elsewhere. The primary held-family replication pools partitions 1–5 under the original registration. Report the unusually large connected component at index zero separately. The protein split is secondary. Retain the direct estimates and the closest earlier predictions as separate comparisons.

Compare biological alignment with reassignment matched by source support and feature availability. Separate the effect of training jointly from that of projecting a private donor regression afterwards. Compare global whole-protein evidence with the biological blend, the cavity term with its size-matched random-region counterpart, and the signal of reporting alone. An independent recipient-only permutation must preserve competing scores and overall membership budget exactly. No per-target changes or threshold choices from this evaluation are permitted.
