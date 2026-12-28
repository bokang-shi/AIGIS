# Independent admission on the fixed development benchmark

Both studies below start from the same combined ordering. They ask whether changing the tail of the ten returned proteins improves retrieval while preserving the first three ranks. The primary evaluation uses the original 2,117 eligible targets and 21,856 development queries. MAP@10 averages the 18,164 queries with a measured active. Counts include all development queries. The 18,323 eligible later cases can change. Earlier cases and the alias veto remain fixed. These are exploratory development results. Inherited molecular calibration and the local ranking policy were tuned with development outcomes. No independent-validation claim follows.

The combined starter has MAP@10 of .770772 and includes 19,568 measured active and 7,891 measured weak pairs. The first rank returns 13,428 active and 1,464 weak pairs. A weak pair is a recorded measurement. An unmeasured pair counts in neither column. Each change below is relative to that same starter.

| Study | Variant | MAP@10 | Active in / out | Weak in / out | Net active / weak |
|---|---|---:|---:|---:|---:|
| Adaptive admission | Chemistry and response residual | .771350 | 192 / 78 | 140 / 113 | +114 / +27 |
| Adaptive admission | Additional biological transfer | .771421 | 200 / 75 | 170 / 114 | +125 / +56 |
| Adaptive admission | Support-matched reassignment | .771315 | 184 / 77 | 129 / 115 | +107 / +14 |
| Adaptive admission | Residual omitted | .771127 | 170 / 100 | 91 / 135 | +70 / −44 |
| Change across related series | Historical opportunities | .771375 | 187 / 69 | 139 / 119 | +118 / +20 |
| Change across related series | Same protein | .771343 | 181 / 68 | 139 / 123 | +113 / +16 |
| Change across related series | Related protein | .771439 | 189 / 61 | 139 / 135 | +128 / +4 |
| Change across related series | Reassigned protein | .771351 | 178 / 65 | 137 / 125 | +113 / +12 |
| Change across related series | Randomised direction | .771350 | 173 / 62 | 142 / 131 | +111 / +11 |

**Adaptive admission.** The learner competes across the entire eligible catalogue using recorded activity, reporting, sign conditional on a measurement, and ordering estimates. Historical classifiers supply the starting scores. Calibration uses predictions that omit both the destination role and the example's own role. The chemistry and response variant gained .000578 in MAP@10 with a grouped 95% interval of [−.000719, +.001876]. P10721 accounts for +121 active pairs. All other targets together lose seven. Removing chemical group 7 leaves −9 active pairs and −.000077 MAP. The biological variant exceeds reassignment by .000106 [−.000063, +.000275].

**Change across related series.** The comparison tests whether the direction of a historical change in measured response at a related receptor helps select an entrant. The .771439 variant reaches 19,696 active and 7,895 weak pairs. Its MAP gain of .000667 has grouped 95% interval [−.000563, +.001897]. The gain over reassignment is .000088 [−.000094, +.000270]. P10721 accounts for +118 active pairs. Removing group 7 leaves +8 active, −15 weak and +.000043 MAP. Removing the three most favourable groups leaves −.000033 MAP. The two experiments' .771350 entries refer to different predictions.

**Interpretation.** Neither headline variant recovered any designated active in the retrospective 143-query opportunity set. The measurements do not establish a general biological transfer benefit. In a separate technical check on 4,581 reconstructed inputs, adaptive admission moved .777440 to .777569, adding four net active and 60 net weak pairs. That subset cannot replace the fixed benchmark. Keep these admission changes experimental.
