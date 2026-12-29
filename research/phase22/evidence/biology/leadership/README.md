# Can the predictor replace its leader or admit a stronger outsider?

## Decision

Keep the locked replay as the main paired comparison. A trial that frequently replaced the first target lost actives in both strategies. The highest exploratory scores alter 1,790 Independent lists and 418 Joint lists relative to the pre-admission starting points. Most of those changes have no measured benefit. Nearly identical scores are available with fewer weak returns. The benefits over the starting point disappear when the three most favourable chemical groups are excluded. None of these settings is a release default.

| Mode and intervention | MAP@10 | Change vs start | Nominal 95% group interval for change | Actives at ten | Weak at ten |
|---|---:|---:|---:|---:|---:|
| Independent start | .78007651 | — | — | 19,757 | 7,743 |
| Allow a new first choice, primary | .77302196 | −.007055 | [−.013507, −.000602] | 19,757 | 7,743 |
| One admission, highest tied example | .78013950 | +.000063 | [−.000042, +.000168] | 19,767 | 7,794 |
| One admission, protected | .78008682 | +.000010 | [−.000044, +.000065] | 19,760 | 7,741 |
| Joint start after early exchange | .82515334 | — | — | 20,438 | 8,230 |
| Allow a new first choice, primary | .81417237 | −.010981 | [−.020279, −.001683] | 20,438 | 8,230 |
| Historical support, three changes | .82518087 | +.000028 | [−.000066, +.000121] | 20,438 | 8,230 |
| Three changes plus admission | .82520331 | +.000050 | [−.000053, +.000153] | 20,441 | 8,288 |
| Three changes plus protected admission | .82519191 | +.000039 | [−.000063, +.000140] | 20,440 | 8,226 |

All rows use the original development roster of 21,856 queries, 18,164 with measured actives. Changes can apply to 18,323 later queries. Exclude the alias and preserve the earlier bank. Independent Prediction uses no other query in the library. Joint Prediction retains its existing peer context. Every count is a query–target occurrence. A weak entry is measured. An unmeasured replacement is unknown.

The original comparison against Phase XX in [unionB](unionB/effects.tsv) is paired on the same roster. Independent adds 71 measured actives and removes 101 weak occurrences at ten for the example above. Joint adds 219 and removes 255. The nominal intervals on the respective MAP changes are [−.00030, +.01770] and [−.00459, +.03237]. Post-selection makes them descriptive. No reserved outcomes were used.

## What was tested

1. [Primary first-choice challenge](firstCompare2/policies.tsv). Four excluded roles, two strategies, four feature or weighting conditions and four estimators give 128 fits. Each model sees paired contenders from autonomous proposal sets. The primary normal condition is `vote_3_070_080`. It proposes 941 and 747 changes. The first gains 106 active leaders but loses 361. The second gains 58 and loses 463. The 1,536 policy rows include correlated controls. Reassignment and omission affect downstream features only.
2. [Historical support](firstOld2/policies.tsv). Require additional evidence from previously issued orders. The primary choice still trails at .777115 and .821607. Of 1,208 rows, the selected Joint `family` fit with `isolated_council_2_200_rescue` changes three lists, gaining two active leaders and losing one. It also adds a measured weak leader. The fit changes chemical-group weighting. It does not withhold protein families.
3. [Admission](admitC/decisions.tsv). Use the same autonomous eight and allow at most one new target per query at ranks four to ten. The 336 rows distinguish direct absolute evidence from pairwise votes. The two maximum examples use `plain_10_margin` and `plain_10_yield`. The equivalent `plain_00` settings return 53 and 91 extra weak interactions, respectively, instead of 51 and 58. No benefit can be attributed to the new pairwise model from those absolute scores. The protected alternatives use `plain_35_protected` and `margin_35_evidence`.
4. [Combined replay](unionB/scores.tsv). Apply the selected edits in both orders and verify identical predictions before scoring. Verify the complete ranks against the original grader and a second direct AP calculation. The best Joint score above uses two exploratory decisions made after examining development data. Its excess over .825153 is smaller than the observed variation among chemical groups. See [subgroup changes](unionB/subgroups.tsv) and [paired effects](unionB/effects.tsv).

## Reproduction with the licensed private data

Start with the [direct replay](../replay/README.md) and [early exchange](../early/README.md). Set `AIGIS_PRIVATE` to the retained runtime root. Use a new private runtime with the original locked inputs to repeat the study. Issuers refuse existing output receipts. Do not overwrite the origin. The [source map](../../../studies/biology/contest_inputs.json) lists the 19 paths relative to research/phase22, their hashes, and eight forecast cases. Assemble map entries at their keys in a private work directory. Use the [v12 fit environment](../../../studies/ranking/study_v12/README.md) with 20 CPU threads per unit, GPU visibility disabled and four excluded roles. Run `ranking/leader22.py` with the two arguments for each case. Place the paired `issued.npz` and `issued.json` in `phase22_2026-12-29/results/ranking/prospect/<case>` beneath the runtime. Receipts identify the historical issue. Reissued models can have different job metadata. Compare array signatures, model versions and source hashes first.

Run from `research/phase22/studies/biology` with the original forecast data and Python assertions enabled.

```sh
python first_issue22.py firstCompare2 aCrownI2 aCrownJ2 aSwapI2 aSwapJ2 aOffI2 aOffJ2 aSizeI2 aSizeJ2
python first_read22.py firstCompare2
python first_history22.py firstOld2 firstCompare2
python first_read22.py firstOld2
python invitation_issue22.py admitC firstCompare2
python invitation_read22.py admitC
python compose22.py unionB
```

For a replay from the sealed decisions alone, the final command reads the preceding archived receipts and actions. The pinned digests are for those original files. A regenerated issue may require a separate provenance record. Check the ordered-array hashes against the published score table. Keep model weights, input compounds, row-level decisions and predictions private.
