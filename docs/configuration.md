# Chemical configuration reference

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

`ChemicalPredictor(reference_path, configuration=...)` accepts a preset name, `ChemicalConfig`, dictionary or JSON path. Unknown fields, unsupported combinations and invalid values fail explicitly. A custom configuration uses exactly the requested generator and components; it has no implied scientific performance validation.

| Field | Supported values / meaning |
|---|---|
| `name` | Nonempty descriptive label; it does not select a different hidden algorithm. |
| `fingerprint` | `morgan` (binary) or `maccs`. |
| `radius` | Nonnegative integer for Morgan; exactly 0 for MACCS, where radius is inapplicable. |
| `fingerprint_bits` | Positive integer for Morgan (presets 2048); exactly 167 for MACCS. |
| `bond_types`, `chirality` | Boolean Morgan generator switches. MACCS requires True/False respectively, avoiding silently ignored switches. |
| `similarity` | `dice` or `tanimoto`. Binary Tanimoto uses the exact Phase III float64 transform `T=D/(2-D)`. |
| `retrieval_policy` | `fixed_k` in this version. Stable descending similarity, original reference position for ties, exclusions before cutoff. |
| `ligand_k` | Positive reference-ligand budget k; fewer may remain after exclusion. Ligands without eligible targets are retained in retrieval. |
| `similarity_threshold` | Must be None for the implemented fixed-k policy. Threshold/adaptive policies remain research-only, and are rejected here. |
| `scoring` | `maximum`, `count`, `sum`, `mean`, or the MACCS/Dice historical `id_order` control. |
| `association_weighting` | `binary` only. Activity and confidence modifiers require further data contracts and are rejected. |
| `score_normalization` | `none`, or explicit `divide_by_retrieved` for count/sum. Actual retrieved ligand count is used, including ligands without eligible targets. |

Final target budget **K** belongs to `predict(..., top_k=K)` or `result.top(K)`, not to reference retrieval or the evidence vector. None returns the complete target ranking; zero returns an empty final list without changing C. Negative/noninteger budgets are rejected.

## Named presets

| Name | Fingerprint | Similarity | k | Scoring / C |
|---|---|---|---:|---|
| `moltarpred_refined` | Morgan radius2, 2048 bits, bond types on, chirality off | Dice | 50 | Raw positive supporting-ligand count; recommended primary research ranking baseline. |
| `moltarpred_max` | Morgan radius3, 2048 bits, bond types on, chirality off | Dice | 500 | Maximum supporting similarity; high-candidate-coverage alternative. |
| `moltarpred_2025` | MACCS | Dice | 10 | Numerical ChEMBL target-ID ordering of the target union; C retains actual maximum similarity. |
| `aigis_default` | Same method as `moltarpred_max` | Dice | 500 | Preserved v0.1.0 behavior and constructor/CLI default. |
| `maccs_anchor` | MACCS | Dice | 100 | Preserved maximum-similarity anchor. |
| `moltar_pred_2025` | Same method as `moltarpred_2025` | Dice | 10 | Preserved v0.1.0 name. |

The recommended preset is an explicit research choice; it does not silently replace `aigis_default`. `RECOMMENDED_PRESET` is exported for callers who want that choice.

## Scoring and evidence units

With positive supporting similarities x1..xn for a target, maximum is max(x), count is n, sum is sum(x), and mean is sum(x)/n. Unsupported targets receive zero. Count/sum/mean ignore zero-similarity ligand contributions, following Phase III. Maximum/historical mode preserves v0.1.0 support bookkeeping, including zero-similarity union membership in the historical control. That edge case has an explicit synthetic test; no benchmark neighbor is altered to force a result.

By default C contains **raw counts** or raw sums. It is float64 for integration compatibility, with integral values for raw count scoring. The `supporting_ligand_counts` feature is int64. Neither is a probability. Phase III stored count/k and sum/k; request `score_normalization='divide_by_retrieved'` to reproduce those units. Multiplying a saved normalized float by k can introduce a last-ULP artifact: validation independently reconstructs integer counts, checks them exactly, then checks C/k against the frozen vector exactly.

All evidence-based target ranks use score descending, earliest supporting-ligand rank, then original global protein index. They do not use maximum similarity as an additional hidden tie breaker for count/sum/mean. The historical control separately orders numerical ChEMBL IDs. K truncation does not recompute or rescale any evidence.

Binary Dice/Tanimoto are monotonic and preserve fixed-k maximum rankings. Their numerical scales can affect sums, means and future integration. The Phase III transform convention maps two zero-bit fingerprints to zero evidence; this convention is documented rather than silently substituting a native library's empty-set convention.

## Custom configuration

```python
from aigis import ChemicalConfig, ChemicalPredictor

custom = ChemicalConfig(
    name='custom_r2_tanimoto_mean', radius=2, fingerprint_bits=2048,
    bond_types=True, chirality=False, similarity='tanimoto',
    retrieval_policy='fixed_k', ligand_k=100, scoring='mean',
    association_weighting='binary', score_normalization='none',
)
with ChemicalPredictor('/path/to/reference', custom) as predictor:
    result = predictor.analyze('CCOc1ccccc1')
    top10 = result.top(10)
    C = result.vector
```

Create a predictor with the desired immutable configuration. Missing exact custom fingerprints may be generated in memory using that generator; this can be expensive on a large reference. An explicitly checksummed overlay avoids repeated generation without duplicating the database. No fallback to another fingerprint, metric or score occurs.
