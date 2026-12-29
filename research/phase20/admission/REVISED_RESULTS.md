# Independent reporting on regenerated revision E

**Recommendation.** Keep the reporting-only operator as an opt-in study. On both fresh upstream calibration settings the average improvement is still positive after omitting the three most favourable groups. The first-place intervention does not have that support.

## What changed

Run the [predeclared replay](REVISED_CHECK.md) with no additional fit. Both streams contain the same 4,581 chemistry-eligible Original queries in role zero and use matching native candidates, fingerprints and feature packets. All 4,581 passed the operator. One later collision stays outside this audit. Average precision at ten uses the 3,699 positive-bearing molecules. All recorded active and weak events count for the exposure measures. The intervals are paired over the 330 original chemistry/publication groups. Both source packets explicitly declare `grouped-technical-only` and `eligible_for_scored_development=False`. This diagnostic checks an existing procedure across upstream numerical conventions and reuses earlier development data and globally optimized features. Exclude these numbers from model selection, pooled benchmarks and independent validation claims.

| Incoming mode | Initial MAP@10 | Reporting only | Difference [95% interval] | Active total before → after | Weak total before → after |
|---|---:|---:|---:|---:|---:|
| Historical | .773867 | .774616 | +.000750 [+.000184, +.001315] | 3,679 → 3,682 | 1,999 → 2,000 |
| Prior | .774533 | .775271 | +.000737 [+.000200, +.001275] | 3,679 → 3,682 | 1,997 → 1,998 |

The operator changed 3,965 lists (413 memberships) in Historical and 3,931 (429 memberships) in Prior. It retained all three initial positions, including 2,749 active first choices on each starter. Both gained three active and one weak measurement without displacing any known active or weak. Positive group changes outnumbered declines 31 to 17 and 30 to 19. Omitting the most favourable group left +.000594 and +.000599. Omitting the three most favourable groups left +.000400 and +.000417.

The differences in reporting benefit from [revision C](FRESH_RESULTS.md) are −.000039 [−.000144, +.000066] and +.000015 [−.000078, +.000107]. Agreement alone changed MAP@10 by −.000395 and +.000134, with −1 and +5 net active first choices. The combined procedure scored .774187 and .775339, with changes of +.000320 [−.002018, +.002658] and +.000806 [−.001531, +.003142]. The combined changes become −.000507 and −.000029 when each most favourable group is omitted. These checks do not isolate the contribution of correctly aligned protein features.

## Reproduction

Use [revised_workers20.py](revised_workers20.py) with [revision_replay20.py](revision_replay20.py) and the private release `c66018975b233c5b`. Four CPU workers issued consecutive blocks on Historical and Prior without outcomes, with singleton, permutation, repeated-input and intentional alert checks. The collector bound both matching feature streams before [revised_reader20.py](revised_reader20.py) read any outcomes. The input and output hashes below are SHA-256.

| Artifact | SHA-256 |
|---|---|
| Historical input, 344342 | `97c2601f5b3b2c389e91238d940a1469e2505aa73de36233bc202cee3917ae62` |
| Prior input, 344343 | `aaf05959805d1211e96e1e38d8e5363651aafd70c3ee39186a1d1681ae7df734` |
| `results/admission/revised_service_A/eligible/replay.json`, jobs 344353 and 344402 | `676e3f936b33d5cc9305f32a255e61c84d91b09dda1d30c6b1778216b72447df` |
| `replay.npz` | `1b2db794ecc1eb5ef304b8161e76d977ad5775aa9c14d09979539e4a078d2091` |
| `assessment.json`, job 344414 | `1e8b14062255969b44284b1f81bef59e1e0b920ad86a33748d75b1ae8d0be8f5` |

