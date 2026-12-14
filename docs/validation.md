# Chemical-engine validation

These checks cover the original chemical presets. For the RC4 compact and paired predictors, see [installation checks](local-prediction.md#testing-the-installation). The [interactive benchmark](https://bokang-shi.github.io/AIGIS/research.html#benchmark) uses the 45-drug development summaries in the public files below. Retrieval size *k* counts ligands. Return size *K* counts proteins.

At each cutoff, recall divides hits by the number of known targets for a drug. Precision divides hits by *K*. Average precision sums precision at the ranks of hits up to *K* and divides by the full number of known targets. The table reports the mean across eligible drugs. See [the scoring function](../scripts/validate_equivalence.py).

## Version 0.2 refined and regression checks

The refined preset was freshly predicted for all 100 structures. `validation/refined_equivalence.json` records exact retrieved positions/IDs/similarities, supporting sets/features, raw integer counts, C/k equality to the frozen Phase III vector, supported tie ranks and complete target orders. All 280 primary per-drug metric rows at K=5/10/20/50 agree (absolute tolerance 1e-14). Additional alias and custom Dice/Tanimoto/maximum/count/sum/mean/normalization checks are software checks, not a new optimization grid.

```bash
python scripts/validate_refined.py \
  --reference /path/to/refined-reference \
  --phase3-data /path/to/phase3-runtime \
  --phase2-data /path/to/phase2-runtime \
  --phase2c-data /path/to/phase2c-runtime \
  --output /path/to/local-refined-validation \
  --summary-output validation/refined_equivalence.json
```

The original validation command below was also rerun on v0.2.0 against the overlay: all 300 original query/preset comparisons and 840 primary metric rows passed, recorded in `validation/v010_regression_020.json`. The old `validation/numerical_equivalence.json` and environment report remain the dated v0.1.0 evidence. Aggregate summaries contain no real query structures, IDs, labels or machine-specific research paths. Raw per-query outputs stay external.

The expanded suite covers all six presets, invalid/unsupported custom combinations, R2 generation, both coefficients, four aggregators, multiplicity, first-support/global-index ties, zero/empty support, raw/normalized units, reuse, k/K, exclusions, indexing and checksummed reference overlays. A wheel built solely from tracked source is installed into a clean environment and tested, including unseen-query execution. See the current environment report for exact results.

## Original validation method and historical record

Validation replays all 100 frozen query structures through the reusable API for each of the three named presets. It does not select parameters, query saved predictions at runtime, or modify historical results.

```bash
python -m pip install '.[validation]'
python scripts/validate_equivalence.py \
  --reference /path/to/aigis-reference \
  --workspace /path/to/research-workspace \
  --phase2c-data /path/to/phase2c-runtime \
  --phase2-data /path/to/phase2-runtime \
  --phase2b-data /path/to/phase2b-runtime \
  --biology-data /path/to/prepared-biological-data \
  --output /path/to/local-validation-results \
  --summary-output validation/numerical_equivalence.json
```

Per-query evidence/metrics stay in the external output folder. Only a sanitized aggregate JSON containing counts, metrics, software versions and checksums is suitable for Git. No raw benchmark labels, query IDs/SMILES, real protein mapping, large arrays, credentials or machine-specific paths are included in that summary.

The script checks:

- Exact reference ligand identities, positions and stable ordering.
- Exact individual Dice values and per-target supporting ligand/score sequences.
- Exact complete maximum-evidence vectors, support ranks and full protein rankings.
- SMILES-only and explicit-known-ID exclusion consistency on the preserved benchmark mask.
- Precision@K, Recall@K, MAP@K, candidate recall and candidate count for P at K=5,10,20,50, compared with archived per-drug metrics to absolute tolerance 1e-12.
- The exact compact target order and original global protein index, existing PPI metadata, sequence-matrix hash/provenance and index projection.

The legacy ID-order score file contains a union indicator; the API's maximum-Dice C vector is checked against the original maximum feature array instead. Historical ordering itself remains exact. This distinction is recorded in the summary rather than altering either historical output.

The completed run passed 300 query/configuration comparisons and 840 eligible-drug metric rows. The primary restricted cohort remains 70 drugs, split 45/25; empty primary annotation sets are not given an invented recall denominator. Full 100-drug historical results are different evaluation conditions and are not substituted.

The synthetic `unittest` suite uses only explicitly synthetic references and checks valid/invalid inputs, the exact generator, Dice, support multiplicity, ties, k/K, empty/unsupported cases, query identity/salt/stereo/parent exclusions, unseen queries, CLI behavior, index mismatch and checksum corruption. A clean wheel installation with pinned dependencies passed all 19 tests, `pip check`, and a real-reference unseen-query API check.

This establishes software equivalence to Phase II-C, not independent model validation, new scientific improvement or confirmed binding. These software checks do not establish that one preset is generally preferable. Re-run the equivalence command after any chemistry, data, exclusion, index or dependency change.
