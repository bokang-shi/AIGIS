# Phase III-B software consolidation

Version 0.2.0 consolidates the selected refined MolTarPred research baseline into a modular chemical pipeline. It does not perform a new parameter search or implement biological propagation. The existing constructor/CLI default and all three v0.1.0 preset definitions are preserved.

The new named presets are `moltarpred_refined` (Morgan r2/2048, Dice, k50, raw supporting count), `moltarpred_max` (the preserved Morgan r3/2048/Dice/k500 maximum method), and `moltarpred_2025` (an alias for the preserved restricted-human MACCS/Dice/k10 numerical-ID control). Both Morgan presets enable bond types and disable chirality. Association weights are binary.

## Selection evidence and interpretation

The complete Phase III study retained 7,267 prediction cases across staged chemistry, association, network, operator, integration and control comparisons. This is not a claim that 7,267 statistically independent algorithms were tested. Ten repeated five-fold compound-grouped and scaffold-grouped evaluations used nested training-only selection, predefined precision/candidate/nonempty safeguards, paired group uncertainty estimates and a simplicity rule. The selected all-development configuration was Morgan r2/k50/count. Adoption as the primary ranking baseline is the subsequent research decision; it is not evidence of universal superiority or the official published MolTarPred algorithm.

The chemical selection procedure's compound OOF MAP@10 difference from the fixed previous default was -0.19 percentage points (95% exploratory interval -6.82 to +6.49). On the previously examined 25-drug exploratory subset, the frozen count configuration had MAP@10 35.67% versus 33.05%, difference +2.62 pp (95% interval -5.75 to +12.24), with substantially lower candidate recall: 55.76% versus 73.44%. The candidate-recall difference was -17.69 pp (95% interval -31.33 to -6.35). This is a small, statistically inconclusive ranking improvement with a material coverage trade-off. Retain the maximum method for high-coverage comparison and future biological integration experiments, using refined count as the primary ranking comparator.

## Explicit implementation decisions and discrepancies

1. **Raw count interface:** Phase III stored n/k. The requested public C is raw n. Fresh validation independently reconstructs integer support, checks raw C exactly, and checks C/k against the frozen vector exactly. Complete target orders and metrics remain unchanged. Optional count/sum division by actual retrieved count is explicit.
2. **Positive support and ties:** Count/sum/mean reproduce Phase III's positive-similarity support rule and score/earliest-support/global-index ties. The old maximum/historical bookkeeping is retained for compatibility. Unsupported API support ranks use the old sentinel; Phase III cached full-reference ranks even outside retrieval. Supported ranks agree exactly; unsupported sentinels cannot affect rankings.
3. **Minimum reliable component surface:** MACCS/Morgan, Dice/Tanimoto, fixed-k, maximum/count/sum/mean and binary weights are implemented. Adaptive/threshold retrieval and activity weighting remain research-only and fail explicitly if requested. No normalization or similarity fallback is hidden.
4. **Reference overlay:** A schema-2 fingerprint-only overlay binds an immutable schema-1 base by manifest SHA-256, reference count and exact protein-index metadata. It adds the R2 cache while inheriting the original SQLite/index/MACCS/R3 caches, with no database copy or recuration. Old schema-1 bundles still load.
5. **Repository completeness:** An unanchored `data/` ignore pattern had excluded required `src/aigis/data` Python modules from the earlier Git tree, despite local wheel validation succeeding. The root data exclusion is now anchored and project-authored package modules are included. Clean installation must use a tracked-source archive, preventing ignored local files masking a broken Git installation.
6. **Remote continuity:** Two pre-existing README edits on remote main were preserved by fast-forward before implementation. GitHub was observed public during this task, contradicting the historical private-status assumption. Visibility was not changed, and no licence was assigned. Only software, synthetic tests and sanitized aggregate evidence are included.

## Validation

See [validation results](validation.md), `validation/refined_equivalence.json` and `validation/v010_regression_020.json`. Real benchmark structures, labels, per-query outputs and large reference files remain external. Validation predictions are generated freshly; saved rankings are comparison expectations, never prediction outputs. These checks establish implementation equivalence on an already examined benchmark, not independent scientific validation.

Remaining work is independent scaffold/temporal evaluation and controlled biological research. Raw count C and maximum-similarity C have different units and coverage; future modules must consume explicit configuration/index metadata and retain matched k/K and chemical-only controls.
