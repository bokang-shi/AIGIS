# Direct predictions from raw SMILES across the Original population

**The prespecified assigned-sign model achieved .623358 MAP@10 on 21,841 eligible inputs.** An equal mixture reached .626869. It returned 42 additional active and 327 additional weak targets at ten. Its paired difference from the assigned model was +.003511 with a 95% study-cluster interval of [−.000654, +.007675]. Keep both reported and retain assigned as the reference.

This is grouped retrospective development. It uses freshly recomputed molecular fields and predicts all 2,117 eligible targets before truncating to ten. Each prediction omits its query's entire development role from model fitting. Each of the two clocks has separate reference support, calibration data and four role omissions. None of the 46- or 72-candidate legacy slates, Phase XV global policy weights, Phase XVI global map choices or reviewed orders enter the predictor. The experiment design was informed by prior investigations of these data. No independent validation, matched competitor claim or prospective publication cutoff follows.

| Population | Eligible / positive | Assigned MAP | Reassigned MAP | Assigned minus reassigned, 95% interval | Mixture MAP |
|---|---:|---:|---:|---:|---:|
| Earlier | 3,518 / 3,518 | .686490 | .689294 | −.002803 [−.007876, +.002269] | .688971 |
| Later | 18,323 / 14,631 | .608178 | .585896 | +.022282 [+.011795, +.032770] | .611937 |
| Pooled | 21,841 / 18,149 | .623358 | .605939 | +.017420 [+.008747, +.026093] | .626869 |

The historical sign assignment helps the later population. The earlier interval includes zero and the point estimate favours reassignment. Intervals use paired query differences, grouped by study, and the t distribution. They do not adjust for model exploration.

| Pooled method | Hit@1 | Active / weak / unmeasured first | Active / weak at ten | Active above weak |
|---|---:|---:|---:|---:|
| Assigned | .580693 | 10,539 / 1,318 / 9,984 | 16,929 / 6,169 | .727231 |
| Reassigned | .552978 | 10,036 / 1,761 / 10,044 | 16,845 / 6,667 | .670382 |
| Mixture | .582842 | 10,578 / 1,352 / 9,911 | 16,971 / 6,496 | .729296 |
| Reassigned mixture | .557496 | 10,118 / 1,755 / 9,968 | 16,864 / 6,768 | .675405 |

Fifteen identity alerts, fourteen earlier and one later, are excluded. The full roster has 21,856 queries and 18,164 with an active record. MAP and Hit@1 average over the 18,149 eligible positive queries. The AP denominator retains all measured actives including one earlier active outside the eligible target axis. Counts include every eligible input. Preference compares active and measured weak records within the 6,480 eligible queries containing both. Missing targets share a rank below ten. Unmeasured targets are kept separate from weak responses.

## Predictive inputs and verification

* [Original plan](EARLY_PLAN.md) and [carrier study](CARRIERS.md) describe the objectives. Historical references contain 794,027 screened representatives for earlier and 953,394 for later queries. The mixed-vintage B, C, P23 and W masks follow their own clock. A reassignment keeps marginal signs and source strata. The mixture puts equal weight on list probabilities and a normalized product of reporting probabilities with measured-pair sign estimates.
* [Earlier raw worker](earlier_dense20.py) ran 344667, release `ee62523cc500a6ee`. [Later raw worker](../joint/raw_clean20.py) ran 344655, release `0bc87b42a3b8a94a`. The Independent orders were calculated from individual chemical inputs and their historical support before any peer aggregation. All eight role packets were sealed before [scoring](raw_both20.py) under 344769, release `6e21f57455e71512`. The worker checked source hashes, unmodified role membership and all thirteen original rules. A separate clock evaluator reproduced all 39 metric rows including MAP, Hit@1 and paired preferences.
* The [aggregate receipt](evidence/raw_clean_summary.json) authenticates [metrics](evidence/raw_clean_metrics.tsv), [paired contrasts](evidence/raw_clean_paired.tsv) and [fold results](evidence/raw_clean_folds.tsv). Run `python verify_carrier20.py` to check their hashes, accounting, pooled denominators and paired means without private data.
* In contrast, the [F rerun](TECHNICAL_F.md) uses an older calibrated prefix and one selected role, and serves as a reconstruction check. Its larger MAP cannot be compared directly to the two-clock score above.

## Why 15 fingerprint bits changed

[View-level checks](evidence/torsion_views.json) found exact primary fingerprints on the full eligible population. Earlier, 888 inputs differ in both secondary stereo-sensitive views. The [earlier study](EARLY_RESULT.md) reproduced the historical vectors by removing stereochemistry. The issue here retains the fresh isomeric representation.

Later, eight molecules changed in torsions alone, by 15 bits in total. The original generator computed fingerprints directly from the input atom order while storing canonical SMILES. Parsing that stored text can change the traversal of the same graph. A [controlled round trip](torsion_roundtrip20.py) starting from the original molecule records reproduced the old vectors exactly and then reproduced the new vectors solely by renumbering atoms into canonical traversal order. The inverse permutation recovered all eight originals. Each full InChIKey and each canonical string matched. [Aggregate evidence](evidence/torsion_roundtrip.json) includes RDKit version, input digests and independent checks with and without stereo.

The fresh implementation keeps the consistent canonical traversal without using source-specific permutations. The later assigned order differs from its earlier vector-based calculation at 13 positions in five lists, three memberships and no leaders. The mixture changes 27 positions in seven lists, four memberships and one leader. The table reports the actual reissued rankings.

