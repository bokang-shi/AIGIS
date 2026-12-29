# Direct replay of both original prediction modes

**Development record.** These are archived orders for 21,856 queries and 2,117 eligible proteins. The six-stage product does not infer these exact orders for a new input. The selected operating pair uses the [co-activity study](../../../studies/ranking/study_v15/README.md) followed by [set-conditioned corrections](../../../studies/biology/RESIDUAL.md). The second pair prioritises balance. “Balanced” here identifies an experimental order family. It does not change the packaged objective of that name.

| Policy | MAP@10 | Hit@1 | Hit@10 | Recall@10 | Active at ten | Weak at ten | Preference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent, pre-proteome | .751925 | .713059 | .865448 | .851208 | 19,363 | 7,723 | .844988 |
| Independent, XX | .771439 | .739264 | .879707 | .865077 | 19,696 | 7,895 | .854904 |
| Independent, selected | .780077 | .749394 | .881689 | .867295 | 19,757 | 7,743 | .868772 |
| Independent, balanced | .779885 | .749449 | .881689 | .867339 | 19,758 | 7,764 | .869798 |
| Joint, pre-proteome whole fold | .791518 | .766131 | .892975 | .877850 | 19,941 | 8,462 | .868335 |
| Joint, XX | .811315 | .789584 | .898150 | .885336 | 20,222 | 8,543 | .876623 |
| Joint, selected | .825050 | .803843 | .908886 | .895226 | 20,438 | 8,230 | .903629 |
| Joint, balanced | .824732 | .803843 | .908941 | .895273 | 20,438 | 8,222 | .904198 |

MAP, Hit and Recall average over 18,164 positive queries. AP divides by the full positive count. The counts include all queries. Preference weights each of 6,481 queries with both classes equally and gives half credit when the two candidates are absent. [Pair weighting](pairs.tsv) gives a different estimand. Do not compare it with a response AUROC across the entire receptor panel.

## How the ordering changed

Against XX, 18,080 Independent lists changed, including 2,206 membership changes. They admitted 74 actives and five measured weak entries and displaced 13 actives and 157 weak entries. Joint changed 17,252 lists, including 2,667 memberships. It admitted 227 actives and 15 weak entries and displaced 11 actives and 328 weak entries. All 3,532 earlier queries and later alias 15,874 are unchanged against their own XX versions.

The third position exposes an important trade. Cumulative active and weak counts at three rose by +230 and +300 in Independent and by +414 and +290 in Joint. Weak counts improved at ranks one and ten. The balanced alternatives reduce this early cost by 107 and 72 weak entries relative to the two MAP leaders, respectively.

| Paired MAP difference | Estimate | Conditional 95% interval | Exclude top three improving groups |
|---|---:|---:|---:|
| Independent minus pre-proteome | +.028151 | +.012414 to +.043888 | +.015913 |
| Joint minus pre-proteome | +.033532 | +.009444 to +.057619 | +.013631 |
| Independent minus XX | +.008638 | −.000375 to +.017651 | +.002406 |
| Joint minus XX | +.013734 | −.004758 to +.032227 | +.002013 |
| Joint minus Independent, selected policies | +.044973 | +.027793 to +.062153 | +.032099 |

Use a paired sandwich estimate over 3,407 chemical groups with a Student quantile. Removing three groups ranks them by total improvement and drops all their queries. This sensitivity does not account for selecting models after inspecting the benchmark. On 6,688 later positives below .50 similarity the differences against XX were +.016778 and +.030135. Both intervals cross zero. High similarity above or equal to .70 had smaller gains of +.002025 and +.003036 on 2,244 positives.

## Controlled interventions and replay

- [Candidate challenge](../challenge/summary.tsv) compared 285 possible replacements per query. The highest Independent policy gained one active and added 56 weak entries. No Joint challenger improved MAP over the reference.
- [Fixed replacement budgets](../budget/summary.tsv) permitted multiple replacements. Under the biological demand rule, 644 Independent changes gained six actives and lost one. Weak returns fell by 39. Of 76 weak exclusions, 75 moved to an unmeasured candidate. The Joint pooled safety policy removed 567 net weak entries at a cost of 30 actives. This does not establish an affinity gain.
- [Residual set modelling](../residual/scores.tsv) trained 384 models across modes, roles, held groups, settings and seeds. The declared attention rule lost .002164 Independent and .002120 Joint against v12. Modest, position-specific changes retained useful signals. The [v14 transfer](../onto_v14/scores.tsv) led to .780026 and .825029. The [v15 transfer](../onto_v15/scores.tsv) used the same rules and kept each new member in its assigned position. The incremental uncertainty intervals over v15 span zero. This test retains upstream biological inputs.
- With the private inputs restored, set `AIGIS_PRIVATE` to the runtime root and run `python research/phase22/studies/biology/direct_replay22.py replay_name` from the active checkout with a new name. The [script](../../../studies/biology/direct_replay22.py) first locks selected orders and then reads full development labels. It independently computes the performance numbers from the lists and matches the earlier incremental calculation. It uses the [fit and issue recipes](../../../studies/biology/secondary.json), the [locked orders](locked.json) and the [receipt](receipt.json). The comparison bank contains only reviewed development data.

[Scores](scores.tsv) · [K = 1–10](curves.tsv) · [Membership changes](changes.tsv) · [Paired effects and subgroups](effects.tsv)
