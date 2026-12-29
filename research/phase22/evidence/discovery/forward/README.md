# Which unfamiliar candidates are recoverable next year?

Use 2021 for calibration and 2022 for the first forecast. Add 2022 to the history before forecasting 2023. Exclude receiving-year chemical groups and receiving receptor identities from labelled calibration. The prior nomination systems, modern descriptors and unlabelled annual libraries remain retrospective. The same 38,814 submissions enter both prediction budgets. There are 2,075 unfamiliar active pairs across 35 receptors, plus 1,585 unfamiliar weak pairs. This two-year evaluation excludes 2021 from scoring.

## Separate unfamiliar list

Each cell counts active returns. The two right columns count measured weak returns and distinct active receptors at ten.

| Earlier evidence or rule | At 1 | At 3 | At 10 | At 32 | Weak at 10 | Targets at 10 |
|---|---:|---:|---:|---:|---:|---:|
| Annual neighbours | 3 | 20 | 58 | 102 | 19 | 4 |
| Reciprocal neighbours | 3 | 21 | 61 | 104 | 18 | 4 |
| All inputs, declared mixture | 6 | 14 | 44 | 102 | 18 | 4 |
| Prior ranks, small adjustment | 3 | 19 | 65 | 102 | 24 | 4 |
| Prior ranks, signed adjustment | 16 | 41 | 52 | 137 | 16 | 3 |
| Receptor features within the candidate pool | 1 | 17 | 19 | 256 | 4 | 2 |

The primary model lost 17 active returns to reciprocal neighbours at ten, with 6 gained and 23 lost. The change in recovery was −0.819 percentage points [−2.812, +1.174] across 18 receptor families. The annual results went in opposite directions (21 vs 44 in 2022 and 23 vs 17 in 2023). The selected small adjustment gained nine, lost five and returned six more weak pairs. Its +0.193 point difference has a family interval of [−0.230, +0.615].

The rank model that penalised weak returns found 16 actives across two families at the first unfamiliar position. None of the three reciprocal hits survived. First-position returns were 12 vs 3 in 2022 and 4 vs 0 in 2023. The difference of +0.627 points has a family interval of [−0.214, +1.467]. This lead is worth checking on other years.

The pool of up to 96 addresses contained 265 of 2,075 actives on only eight receptors. At depth 32, a model using receptor summaries within that same pool recovered 256. It depends on chemistry through the pool. A single target supplied 228 hits. The remaining 28 approximate the reciprocal rule's 29 after separately omitting each model's best target. The large raw difference came almost entirely from 2022 (233 vs 81, then 23 vs 23). Report the concentration with the count.

## Competition against established targets

The best exploratory trade at 1,000 substitutions per year recovered four unfamiliar actives, displaced zero established actives and removed two measured weak returns. The gains were all from one receptor and one chemical group. Across 30,451 positive compounds MAP@10 moved .538479 to .538489, a change of +.000010 [−.000010, +.000029]. These data support a separate research list. They give little reason to replace established predictions by default.

[Design](../../../studies/transfer/DEPTH.md) · [Launch settings](../../../studies/transfer/forward.json) · [All policies](ranks.tsv) · [Family and chemistry contrasts](paired.tsv) · [Substitutions](exchange.tsv) · [Receipts](receipt.json)
