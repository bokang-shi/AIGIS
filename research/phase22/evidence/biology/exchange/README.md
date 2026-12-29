# Biological challengers for a strong ten-target list

**Decision.** The proposal set has real headroom. The first calibrated replacement rules were too weak to turn it into an appreciable gain. Keep the v12 order as the control and investigate the value of each proposed exchange.

## How much is reachable?

For 18,323 later queries the same 2,117 eligible receptors compete in each mode. The candidates are the v12 top ten plus 24 bioscience and chemistry proposals. The ceiling replaces and orders these candidates using measured answers. This is an upper bound. It is not a deployable prediction.

| Mode and eligibility | Observed active pairs available | Queries with an active candidate | Ideal MAP on 14,631 positive later queries | Best possible original MAP with earlier rows fixed |
|---|---:|---:|---:|---:|
| Independent, ten | 15,454 | 12,874 | .866360 | .853660 |
| Independent, 34 | 16,072 | 13,311 | .898217 | .879320 |
| Joint, ten | 16,130 | 13,367 | .900847 | .881750 |
| Joint, 34 | 16,551 | 13,644 | .921417 | .898319 |

The additional 618 and 421 available positives are distributed over 576 and 385 queries. The first ten already contain enough signal for an appreciable ordering gain. With the candidate pool fixed, the gap to the ideal ten-target order exceeds the extra room from adding 24 candidates in both modes.

## What did the admission models actually deliver?

| Mode and rule | Original MAP@10 | Active at ten | Weak at ten | New active | Active displaced |
|---|---:|---:|---:|---:|---:|
| Independent v12 | .77952509 | 19,751 | 7,778 | 0 | 0 |
| Independent aligned, highest MAP | .77953121 | 19,752 | 7,792 | 1 | 0 |
| Joint v12 | .82452557 | 20,430 | 8,227 | 0 | 0 |
| Joint all, highest MAP | .82455539 | 20,431 | 8,214 | 2 | 1 |
| Joint all, weak veto after three | .82453016 | 20,430 | 8,153 | 1 | 1 |

The selected MAP changes have nominal chemical-group intervals [−.000006, +.000018] and [−.000044, +.000103]. Both are compatible with no gain. The weak veto removed 75 measured weak pairs and introduced one other. Its net change of −74 has interval [−156.4, +8.4]. Moving directly to a strong measured-sign objective suppresses far more weak returns but sacrifices hundreds of active predictions. No policy was promoted.

The counts at ten above include the fixed earlier queries. Original MAP uses 18,164 positive queries. The full table preserves all 320 alternatives per mode. Five objectives, four evidence views, two modes, four outer roles and four inner chemistry partitions produced 640 fitted components. Each inner fit uses other disjoint chemical groups **inside the same role**. Its primary sources had omitted that entire role. The recalibration therefore uses additional development labels within that role and requires a distinct transfer test. The common candidates and the incumbent already embody biological information.

Among 80 like-for-like comparisons with reassigned inputs, aligned inputs have higher AP on 24 Independent and 49 Joint policies. No Independent and six Joint nominal intervals exclude zero in the favourable direction. Policies overlap heavily. These counts are descriptive. The [full biological comparison](../competition/README.md) addresses a different question by refitting the primary predictors.

[Method](../../../studies/biology/EXCHANGE.md) · [Run signatures](../../../studies/biology/exchange.json) · [Availability](availability.tsv) · [All policies](summary.tsv) · [Paired effects](effects.tsv) · [Matched contrasts](conditional.tsv) · [Roles](roles.tsv) · [Difficult subsets](subgroups.tsv)
