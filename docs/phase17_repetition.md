# Downweighting repeated comparisons in conditional transfer

This extension fits the [cycle model](phase17_cycles.md) with a separate ridge penalty for each retained measurement. It applies to a binary table in which an observed weak measurement is distinguishable from an absent measurement.

A comparison involving two ligands and two proteins needs four observations. An edge surrounded by many such complete rectangles participates in many related comparisons. Count them independently of the directions of preference. For incidence matrix A on the alternating-cycle support, the number c for observed ligand i and protein j is

    c[i,j] = (A Aᵀ A)[i,j] - degree[i] - degree[j] + 1

Take the square root of one plus c, divide by its geometric mean across edges and clip it to [0.04, 25]. With the resulting vector v, product kernel K and incidence null basis N, solve in the smaller system

    Nᵀ (K + 0.5 diag(v)) N θ = Nᵀ y

The prediction uses Nθ. Every ligand and protein still has zero net weight. The rule recovers the uniform ridge when all edges share the same rectangle count. An edge outside a rectangle can still contribute through a longer alternating path. Compute v on the retained support after resolving duplicate measurements.

```python
import numpy as np
from aigis.phase17.cycles.model import Support
from aigis.phase17.curvature.repetition import fit_repeated

# Synthetic assays. Ligands and receptors each have their own index axis.
d, t = np.indices((3, 3)).reshape(2, -1)
support = Support.prepare(d, t, (d + t) % 2)
fit = fit_repeated(support, np.eye(3), np.eye(3))
result = fit.evaluate([[0.8, 0.2, 0.1]], [[0.9, 0.2, 0.3]])
print(result.raw, result.unit)
```

Rows of each query similarity matrix compare one query to the ordered training entities on that axis. For scoring, centre each query against the corresponding mean training similarities, then centre the row, multiply the two similarities on each retained edge and project onto the fitted coefficients. The unit score divides the prediction by the Euclidean norm of its linear influence on the training labels, floored at 1e-5.

For the optional two-protein-view route call `aigis.phase17.curvature.repetition.evaluate` with the same inputs as `curvature.routing.evaluate`, omitting `variance_floor`. Supply one or more alternate binary label vectors preserving both marginal counts on the retained support. The uniform and Fisher fields of the shared return structure both hold the repeated-comparison unit score in this variant. The gate blends this value with its control-standardised version and a separate free-intercept prediction. The returned values rank hypotheses. No unseen query needs another test query, and the method does not infer true inactivity from missing data.
