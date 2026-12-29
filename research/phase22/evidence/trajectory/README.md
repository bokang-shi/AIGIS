# Original development benchmark · comparison record

[Machine-readable landmarks](original.tsv) · [Six input digests](sources.json) · [Table generator](../../manuscript/trajectory22.py) · [Current ordering study](../../studies/ranking/study_v12/README.md)

This is a development history of the same 21,856 predictions over 2,117 eligible proteins. MAP@10 is calculated over the 18,164 queries with at least one measured active. Entry counts include all rows. The earlier comparison includes 18,324 later inputs and 3,532 earlier ones. In the Phase XXII interventions 18,323 later inputs may change. The earlier outputs and one protected later alias stay fixed. The table is deliberately separate from [installed modes on the later bank](../operating_modes/README.md) and [reviewed coverage](../discovery/README.md).

## Matched population, changing methods

| Checkpoint | Independent MAP@10 | Joint MAP@10 | Interpretation |
|---|---:|---:|---|
| Pre-proteome comparison | .751925 | .791518 | Adapted production reference and balanced whole-fold comparison |
| Two-bank review | .753735 | .791596 | Selected review. Without the pairwise leader, an Independent sensitivity reached .753823. |
| XVIII | .758291 | — | Highest pooled Independent order. Balanced admission reached .758003 with 290 fewer weak entries at ten. |
| XIX | .769205 | .810449 | The Joint union has the numerical lead. The previous-prefix reference used for subsequent comparisons was .810010. |
| XX | .771439 | .811315 | Selected historical admission and protected first-place selection |
| XXI | — | — | No separate, attributable checkpoint in the recovered evidence |
| XXII | .776126 | .820402 | First disjoint-scope leader studies, before their companion interventions |
| XXII-2 | .776780 | .822068 | Balanced development variants |
| XXII-2 with historical evidence | .776922 | .822220 | Count and survey variants before local polarity |
| XXII-2 with ordering, without polarity | .777951 | .822916 | Original leaders unchanged in this ordering step |
| XXII-2 with polarity and ordering | **.779525** | **.824526** | Selected development orders. Joint with all direct final relation inputs retained gave .824292. |

A dash indicates that this record has no separate value for the checkpoint. Carrying an earlier score forward would obscure its provenance. The Phase XX rows are recovered by reversing the paired changes in the [original results](../ranking/original.tsv). Their final decimal places reflect rounding of the source scores. Other historical scores retain their reported precision. See [Phase XX closeout](../../../phase20/CLOSEOUT.md) and the [historical assay limits](../ranking_history/RELEASE.md) before interpreting change across periods.

## What changed at the top of the list?

The two selected orders added .008087 Independent and .013210 Joint MAP@10 over Phase XX, with nominal paired group intervals [−.000923, .017096] and [−.005271, .031691]. These estimates include the concentrated polarity intervention and training-resource changes. The corresponding active and weak counts at ten changed from 19,696 / 7,895 to 19,751 / 7,778 in Independent and from 20,222 / 8,543 to 20,430 / 8,227 in Joint. The full historical changes involve both membership and order.

The final ordering step by itself changed neither membership nor the first prediction. It improved MAP in all four later roles for both methods. At depth three the number of measured weak returns also rose. The [ordering study](../../studies/ranking/study_v12/README.md) reports the paired effects and subgroup checks. Removing direct relation features only at this stage leaves earlier protein evidence intact. For a matched intervention across the candidate axis, use the [biology study](../biology/README.md).

These results apply to the repeatedly inspected development roster and its specified libraries. Fresh inputs, other library layouts, the reviewed-human catalogue and the independent reserve require separate evaluations.

## Active research beyond the versioned tables

The [active checkpoint](https://github.com/bokang-shi/AIGIS/blob/7ac6500c38d6038e8768e9063c3c4e14335f4b1b/research/phase22/evidence/biology/replay/README.md) reconstructs and scores all lists directly, including [v14](https://github.com/bokang-shi/AIGIS/blob/7ac6500c38d6038e8768e9063c3c4e14335f4b1b/research/phase22/studies/ranking/study_v14/README.md), [v15](https://github.com/bokang-shi/AIGIS/blob/7ac6500c38d6038e8768e9063c3c4e14335f4b1b/research/phase22/studies/ranking/study_v15/README.md), a residual correction and their balanced variants. MAP@10 reaches .780077 and .825050. The [K curves](https://github.com/bokang-shi/AIGIS/blob/7ac6500c38d6038e8768e9063c3c4e14335f4b1b/research/phase22/manuscript/figures/original/CAPTION.md) show the early weak trade. The [single-exchange follow-up](https://github.com/bokang-shi/AIGIS/blob/7ac6500c38d6038e8768e9063c3c4e14335f4b1b/research/phase22/evidence/biology/early/README.md) gives another Joint order at .825153, with an interval on the change of [−.000145, +.000353]. The estimated follow-up gains include policy selection on the same development roster. These results live on the research branch and have no automatic effect on installed models.

## Final exploratory follow-up

In the [combined screening study](https://github.com/bokang-shi/AIGIS/blob/7ac6500c38d6038e8768e9063c3c4e14335f4b1b/research/phase22/evidence/biology/screening/README.md), the numerical maxima were .780165 Independent and .825286 Joint. The paired changes versus the full replay were +.000089 [−.000031, .000209] and +.000236 [−.000094, .000566]. Both original-roster MAP intervals versus Phase XX also include zero. For three-target work, the alternatives at .780090 and .825121 improve the measured active counts at three without increasing the measured weak counts versus Phase XX. These choices use the same development outcomes and do not establish general superiority. The [scores](https://github.com/bokang-shi/AIGIS/blob/7ac6500c38d6038e8768e9063c3c4e14335f4b1b/research/phase22/evidence/biology/screening/choicesA/scores.tsv) and [paired tables](https://github.com/bokang-shi/AIGIS/blob/7ac6500c38d6038e8768e9063c3c4e14335f4b1b/research/phase22/evidence/biology/screening/choicesA/effects.tsv) identify the exact orders. The landmarks file above remains a reproducible record of the earlier releases in this checkout.
