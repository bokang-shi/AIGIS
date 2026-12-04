# Numerical-equivalence validation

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

This establishes software equivalence to Phase II-C, not independent model validation, new scientific improvement or confirmed binding. The strong-anchor difference remains uncertain, as reported in README. Re-run the equivalence command after any chemistry, data, exclusion, index or dependency change.
