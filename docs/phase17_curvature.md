# Profiled response transfer

This research module estimates interaction preferences from an incomplete binary assay table. It needs NumPy, SciPy and the adjoining `aigis.phase17.cycles` package. It contains no drug records or trained parameters.

**Question.** Can measured responses help on a new drug–protein pair after accounting for the tendency of particular compounds and proteins to produce many active records?

## Example

Use one binary value per measured pair. Supply drug and protein indices into separate similarity matrices. For illustration, the two protein views below coincide. In an application the local view can be a sequence alignment kernel and the second view a representation of the protein.

```python
import numpy as np
from aigis.phase17.cycles.model import Support
from aigis.phase17.cycles.randomise import matched
from aigis.phase17.curvature.routing import evaluate

d = np.array([0, 0, 1, 1, 2, 2])
t = np.array([0, 1, 1, 2, 0, 2])
y = np.array([1, 0, 1, 0, 0, 1])
retained = Support.prepare(d, t, y)
null = matched(retained, draws=32, seed=7111)
protein_query = np.array([[0.6, 0.2, 0.4]])
output = evaluate(
    d, t, y, null,
    ligand_kernel=np.eye(3),
    local_kernel=np.eye(3),
    receptor_kernel=np.eye(3),
    ligand_query=np.array([[0.8, 0.2, 0.1]]),
    local_query=protein_query,
    receptor_query=protein_query,
)
print(output.routed[0, 0], output.routed[0, 1:].mean())
```

Each row describes one query. Column zero is the actual response fit. Later columns refit after reassigning outcomes with all observed pairs and both sets of active counts unchanged. The scores rank candidates. They are not probabilities. Use training-only kernels or externally frozen similarities, exclude held entities before fitting and report how controls were sampled.

## Calculation

- Keep the edges whose labels can change at fixed margins. If none exist, this estimator cannot contribute. `Support.prepare` resolves exact duplicates and rejects conflicting labels.
- Fit separate drug and protein intercepts by logistic regression. Let p denote their fitted probabilities, W the diagonal Bernoulli variances and N a basis whose columns sum to zero at each training drug and protein. The implementation eliminates one intercept per connected component. The default variance floor in `evaluate` is 0.00001. Pass zero for unfloored fits where the probabilities are well resolved.
- G is the elementwise product of the drug and local protein similarities, expanded in the order of retained edges. For a query, first centre each view across the unique retained reference entities, then form its product row q. The coefficient vector is `v = A W⁻¹(y − p)`, where `A = N [Nᵀ(G + λ W⁻¹) N]⁻¹ Nᵀ`. Use λ = 0.125. The standardised Fisher score is `0.5 qv / sqrt(q A W⁻¹ A qᵀ)`. The uniform model uses p = 0.5 and W = 0.25 I. A separate ridge model uses the second protein view with one free intercept and penalty 0.5.
- For the query protein, average log(1 + reference measurement count) over reference proteins with weights proportional to exp(5 × similarity). Standardise this average using the leave-self-out mean and standard deviation of the corresponding training estimates. The result is z. Let m be the highest similarity to a drug in the retained graph. No query-to-query relationships are used.
- Let g = sigmoid(3(z − 0.5)) and h = sigmoid(3((z + 9(m − 0.45))/2 − 0.5)). Standardise the Fisher columns together within each row using their mean and population standard deviation plus 0.1. For this adjusted score F, the uniform score U and the ridge score R with a single shared intercept, the routed value is `(1 − g) [(1 − h) U + h F] + 3gR`. These are fixed routing coefficients. Retain the seed, draws, graph order and sampler implementation for reproduction.

## Separate nonlinear fit

`iterative.Nonlinear` implements a different training objective. It minimises binary cross-entropy plus a kernel penalty with free compound and protein intercepts. Pass the two disjoint sets of integer endpoints on retained edges and the corresponding pair Gram matrix. An update replaces the current logits u by a least-squares step on `u + 4(y − sigmoid(u))`. Each step reuses the same constrained inverse, so actual and control fits can be advanced together. The initial step reproduces the uniform model. The returned residuals measure progress towards the likelihood optimum. This branch is separate from the one-step Fisher calculation in `routing.evaluate`.

Both methods use dense Gram matrices on the retained graph. They are intended for individual screens and for studies of conditional transfer. An unreported association is not a measured weak response.
