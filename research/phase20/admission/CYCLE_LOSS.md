# Historical response after controlling both observed margins

For each alias retain its lowest permitted historical address as the molecular representative. Use the same 256 landmark features as the [earlier tensor model](TENSOR.md), including the original scale and kernel factor. Apply the [registered roles](CYCLE.md) and fit signed active indicators on only the movable edges of the measured graph. For a separate treatment include every measured edge. Singleton chemical observations contribute zero after removing the ligand effect.

At observation (i,t), define Z(B) = X_i B_t. Estimate

    min over a, b, B   Σ_e (y_it − a_i − b_t − Z(B)_it)^2 + 3 ‖B‖².

The two intercepts are nuisance effects for the historical ligand and receptor. They are never used to estimate a new molecule's sign. Let P denote the exact projection away from their span. First remove each ligand mean. For incidence matrix A, the remaining protein normal matrix is diag(protein counts) − A' diag(1/ligand counts) A. Remove one arbitrary reference per connected component and solve the reduced positive-definite system. Apply this projection inside, as well as before, the fit. Directly check that the output has zero total at each ligand and protein and that adding arbitrary effects of either leaves the projection unchanged.

Solve (Z' P Z + 3 I) B = Z' P y using preconditioned conjugate gradients. Local covariance blocks approximate the projected normal equations for the preconditioner only. Validate fitted coefficients and projector against a complete small dense solution, then require a verified relative residual on every production solution. Use independent draws of the same-margin reassignment and a conventional within-protein sign permutation. The latter keeps each receptor's measured signs and opportunities while breaking ligand totals. Quantify moved signs rather than assuming all become independent.
