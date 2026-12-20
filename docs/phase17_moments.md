# Estimating the conditional spread without sampling

The analytic variant estimates the effect of preserving every reference compound and protein activity count. It needs the same reference kernels and query rows as the [profiled model](phase17_curvature.md). No control assignments are required. To reproduce the synthetic example, first define the arrays in that example.

```python
from aigis.phase17.curvature.moments import analytic

result = analytic(
    d,
    t,
    y,
    ligand_kernel=np.eye(3),
    local_kernel=np.eye(3),
    receptor_kernel=np.eye(3),
    ligand_query=np.array([[0.8, 0.2, 0.1]]),
    local_query=protein_query,
    receptor_query=protein_query,
)
print(result.score[0], result.expected[0], result.sd[0])
```

On retained edges, let w map binary observations to a query's uniform-curvature score after division by its sensitivity. Fit logistic drug and protein intercepts on the same reference graph, giving probabilities p and weights Wᵢ = pᵢ(1 − pᵢ). Regress w on the incidence design with these weights. Denote residuals by r and weighted leverages by h.

The estimated reference score is wᵀp. Its squared spread is approximated by the sum of Wᵢrᵢ² / max(1 − hᵢ, 0.0001). The inverse leverage complement compensates for variance lost when estimating means in small groups. The computation eliminates the compound intercepts before solving for the protein terms.

The joint support gate chooses between the original uniform score and the score centred on wᵀp and divided by estimated spread plus 0.1. The final gate retains the shared-intercept ridge estimate. These are approximate score moments. To assess whether the identity of measured responses matters, retain explicit fixed-margin controls in a separate evaluation.
