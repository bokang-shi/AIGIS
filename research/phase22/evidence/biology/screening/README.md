# Screening decisions at three and ten targets

The final comparison combines a separate measurement forecast with the earlier [protected exchange](../early/README.md) and [historical support and admission](../leadership/README.md) studies. The following are exploratory development choices, selected after seeing outcomes. None is an installed mode, an independent test or a new production checkpoint.

| Choice | MAP@10 | Δ vs XX, paired chemical groups | Active change at 3 | Weak change at 3 | Active change at 10 | Weak change at 10 |
|---|---:|---:|---:|---:|---:|---:|
| Independent, highest | .78016519 | +.008727 [−.000272, +.017726] | +233 | +117 | +71 | −101 |
| Independent, three-target budget | .78008997 | +.008651 [−.000349, +.017652] | +218 | −4 | +71 | −101 |
| Joint, highest | .82528576 | +.013971 [−.004511, +.032452] | +440 | +223 | +219 | −255 |
| Joint, three-target budget | .82512128 | +.013806 [−.004681, +.032293] | +412 | −13 | +219 | −255 |

All changes use the complete 21,856-query roster and count measured query–target occurrences. MAP, recall and hit rate use 18,164 positive queries. The starting Phase XX scores are .77143853 and .81131524. The highest choices use the same memberships as the corresponding budget alternative. The 95% intervals omit the selection of these rules. Each of these MAP intervals includes zero. The difference at three matters to a screen that stops after three. Weak returns can decline because an unmeasured entry takes the place of a known weak observation.

[All orders and scores](choicesA/scores.tsv) · [Paired comparisons by depth](choicesA/effects.tsv) · [Subgroups](choicesA/subgroups.tsv) · [Issued choices](choicesA/locked.json)

## Design

The licensed prior archive reports 40 fitted calibration partitions. Five group folds within each of four held roles and both strategies exclude the scored chemical groups and molecular owners. These are cross-fitted development labels from inside each role. They do not establish that a historically trained model would work on future inputs. All ten candidate addresses must match the earlier v14 panel, apart from order. The new exchange remains disabled on 50 Independent and 135 Joint rows with changed sets. The original first place remains protected in the veto itself.

The [veto](../../../studies/biology/VETO.md) accepted an earlier proposed swap if predicted weak risk fell and expected active probability declined by at most .025. At three, it gained 3 active [−5.54, +11.54] and removed 183 weak [23.45, 342.55] in Independent, and changed active returns by −4 [−23.99, +15.99] while removing 178 weak [54.44, 301.56] in Joint. Changes are relative to the [.780077 and .825050 replay](../replay/README.md). A rotated-address control lost 11 and 10 active respectively while removing 166 and 118 weak. Most of the reduction comes from moving unmeasured candidates upward. See [128 rows](vetoA/scores.tsv), [flows](vetoA/changes.tsv) and [effects](vetoA/paired.tsv).

A [second protocol](../../../studies/biology/CONSENSUS.md) asked both expert sources to propose the exchange jointly. Its primary condition lost 13 and 7 actives at three while removing 156 and 133 weak. A downstream-permuted expert gave −20/−149 and −16/−125. This supports retaining the veto for this exploratory use. It does not show a general difference between biological and nonbiological methods. [All 192 decisions](voteC/scores.tsv) · [Paired effects](voteC/paired.tsv).

## Reconstruct the four choices

The issued recipe is in [screening22.py](../../../studies/biology/screening22.py). Start with the direct replay. The Independent maximum uses `guard_aligned_active_025`. Joint uses `open_aligned_preference_000`. For the three-target setting use `open_aligned_preference_025` for Independent and `open_aligned_preference_010` for Joint. In the latter comparison 316 and 313 measured weak entries changed to unmeasured, versus three and nine to active. The numerical Joint maxima also include the separate three-list first-choice change from the historical support experiment. The maximum admission settings are `plain_10_margin` and `plain_10_yield` at ranks four through ten. The operators guard the original addresses. No selected updates conflicted.

The score keys are `ind_primary_maximum`, `ind_budget_maximum`, `joint_high_rescue_maximum` and `joint_budget_rescue_maximum`. A stricter admission choice with suffix `cautious` also remains available for comparisons. On the three-target policies these reach .780037 and .825110 with +64/−154 and +218/−317 active/weak at ten over XX.

Start from the [private forecast and replay requirements](../leadership/README.md). The [40 calibrations and their held groups](../../../studies/ranking/study_v19/README.md) are documented separately. The conditional receipt is pinned in [veto22.py](../../../studies/biology/veto22.py). It must match the historical fitted operator and original v14 array addresses. The locally packaged calibration operator contains no fitted weights. Use fresh output folders for each issuer. The final script checks the original veto receipt, which means rerunning with regenerated archives requires comparing decoded arrays and recording new provenance separately.

```sh
python veto22.py vetoA prior
python consensus22.py voteC prior
python screening22.py choicesA
```

Freeze each operating point before using a new roster. Replicate with a strictly earlier training period, fixed library rules and side-by-side evaluation of observed and unknown outcomes. Keep the nominal maximum separate from the more selective operating point.
