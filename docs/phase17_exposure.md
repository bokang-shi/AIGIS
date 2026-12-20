# Historical coverage for a previously untested molecule and protein

The score in `aigis.phase17.curvature.exposure` measures whether reference records similar to the query molecule also cover related proteins. It uses measured pairs and similarity matrices. It does not read outcomes. This is evidence of past assay selection and cannot establish that a compound is active.

For each unique reference pair i, let u and v be the counts of observed partners of its ligand and protein. Give that pair mass (uv)^−0.42. Keep up to 384 observations with greatest chemical similarity c to the query. Multiply mass by exp(12(c − max(c))) and normalise the weights to sum to one. The conditional score is the logarithm of the weighted average of max(s, 0)^4 where s is the similarity between the query and reference proteins. The marginal score uses all the observations and only the degree-based weights. Their difference measures enrichment of receptor support at this query ligand.

```python
from aigis.phase17.curvature.exposure import sequence_coverage

coverage = sequence_coverage(
    [0, 0, 1],
    [0, 1, 1],
    ligand_query=[[0.81, 0.20]],
    protein_query=[[0.55, 0.07]],
    nearest=None,
    temperature=30.0,
)
print(coverage.conditional, coverage.marginal, coverage.enrichment)
```

Each query row can be processed independently. The full-reference enrichment variant above uses all pairs at the sharper chemical bandwidth. Both variants collapse repeated observations of an identical pair. Use the same index axes for the measured pairs and the columns in the query arrays. Training-only controls include receptor-label permutations and removal of chemical conditioning.

One possible protein view is the ordered sequence kernel from `phase16.joint_response.directional_kernel` with adaptive_weight set to 1. Another is `aligned_identity`, which counts aligned residue identities and divides by the geometric mean of the two non-gap lengths. It expects a character matrix with one residue per position. Use it within a curated alignment, and test against an independently permuted alignment that preserves each protein’s composition. Neither option fits held response labels.
