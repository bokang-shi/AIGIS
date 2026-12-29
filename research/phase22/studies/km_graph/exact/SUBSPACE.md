# Exact product kernels on feasible sign assignments

## Motivation

The interaction sketch sometimes distinguishes reports from sampled nonreports. Its apparently strong BindingDB concordance on legal swaps collapsed when large overlapping cycle families were downweighted. One possible limitation is that projecting a random 512-dimensional approximation discards useful combinations of molecular and protein similarities. A second is that the previous residual learner included outcomes that cannot move under the binary constraints. Test both mechanisms with a direct kernel fit. These are already studied development assignments. This is an exploratory response to the prior analyses.

## Training geometry

Construct a separate predictor for each of 96 held rectangles per cohort. Enforce exactly the original two identity and two cluster exclusions. Keep the same five molecular views, twelve protein views, historical training means, normalization, at most 64 training landmarks per side and seeds as the earlier additive study. For each side, the Gram matrix is the dot product of its normalized landmark coordinates. A pair kernel multiplies the corresponding two similarities. This is the exact product of those **finite** feature maps, with no sampled pair coordinates.

Within each eligible training intersection, freeze every repeated address. Direct the edges by sign. Keep only the rows on a directed cycle. Every retained sign can be changed in at least one alternative with identical positive count for every drug and every protein. Choices interact. They cannot generally all change at once.

On this mobile subgraph let `B` be its endpoint incidence matrix after removing one column per component. Let `R` have one column per independent cycle of the underlying undirected graph. Build it from a spanning forest by adding each remaining edge. Choose signs so that `BᵀR = 0` and the extra-edge rows form an identity. Then every difference of feasible assignments lies in the span of `R`. Conversely, for every mobile coordinate there is an admissible alternative which changes it. Averaging those alternatives with the observation gives a point strictly between zero and one in every mobile coordinate. Small perturbations in any direction of the kernel of `Bᵀ` are possible from that point. The bounded bipartite incidence polytope has integral vertices. It follows that the real span of feasible differences is precisely the kernel of `Bᵀ`. The chosen basis need not itself consist of feasible flips.

Fit one score function in this space, with ridge curvature one. If `K` is the product Gram matrix and `Y` the observed binary signs on mobile rows, solve

```text
(Rᵀ K R + λ Rᵀ R) v = Rᵀ Y
α = R v
s(d,p) = Σᵢ αᵢ kD(d,dᵢ) kP(p,pᵢ).
```

This is ridge regression on the features and outcome after orthogonal removal of additive endpoint effects. The factor `RᵀR` compensates for the arbitrary, non-orthonormal basis. Any sum of a ligand and receptor effect vanishes from the right side. Fitted dual weights sum to zero at each historical endpoint. Every forecast is a function of one supplied pair and the eligible historical bank. It needs no receiving graph or held-out neighbour statistics.

## Comparisons

Use the aligned product as the main score. Fit the same system against 24 feasible historical sign choices from the [repeated-control study](REPETITIONS.md), one maximum-change assignment, and a matched receptor reassignment on the original labels. The latter permutes the training-side receptor feature rows, leaving query features, occupancy and labels unchanged. A chemical reassignment serves as a second control. Report the observed score, the mean of the degree-preserving scores and the maximum-change treatment separately. Include squared and local-only kernels, a protein-language kernel and a biological-annotation kernel. Fit an additional full-space control by including all single-address edges of the historical table, retaining every undirected cycle whether or not a legal binary sign change exists. The same additive projection can use information from fixed signs there. Two other regularisation strengths and the explicit observed-minus-control difference are secondary.

Test the main score and a fixed addition of 0.25 times that score to the historical neural anchor. Report ordinary AUROC, average precision and both within-partner measures. Use the same paired cluster intervals as the earlier graph study. Additional strengths and subgroup readings are exploratory. For the shortest directed held cycles, average repeated appearances of a given set of edges before computing sign concordance. Give priority to equal weight per occupied edge and to disjoint chemical and receptor groups. No model or action may be selected per receiving fold.

## Preservation

The fit retains a compressed operator for each main arm, the ordered historical anchor and endpoint identities, receptor and ligand permutations, per-role score and coefficient digests, and the endpoint constraints. Full control vectors are regenerable scratch. Replay requires the original private additive, cycle and repetition training records. The numerical diagnostics compare the sparse cycle solve to explicit interaction coordinates on a synthetic full panel, including arbitrary ligand and receptor offsets and true simultaneous omission of rows and columns.
