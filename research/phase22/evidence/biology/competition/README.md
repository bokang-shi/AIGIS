# Biological alignment during direct competition for all 2,117 targets

On 14,631 active-positive queries the five biological views gained **.026396 Joint MAP@10** against the chemistry control and **.024203** against matched reassignment. The latter comparison holds the number of columns constant. Protein features entered learning, all-target scoring, nomination, receiving and sending. The contact model used only chemistry in all three conditions. In this controlled refit, the largest practical cost was retrieving additional measured weak interactions.

## Equal-cost competition objective

| Molecular evidence | Independent MAP | Joint MAP | Joint active at 1 | Weak at 1 | Active at 10 | Weak at 10 | Recall | Mixed-sign preference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct chemistry | .628886 | .671705 | 9,166 | 1,536 | 13,968 | 6,600 | .787050 | .752352 |
| History of assay relationships added | .639020 | .685920 | 9,498 | 1,489 | 14,044 | 6,789 | .786322 | .771931 |
| Five views reassigned | .632205 | .673898 | 9,252 | 1,544 | 13,940 | 6,649 | .784677 | .759863 |
| Five views aligned | .647181 | .698102 | 9,525 | 1,520 | 14,539 | 7,065 | .819204 | .797157 |
| Five views and assay relationships | .647335 | .695442 | 9,583 | 1,558 | 14,430 | 7,082 | .812086 | .778273 |

Each row uses the same molecular and message objective. Counts use 18,323 later queries. Average precision and recall require an active observation. The sign comparison uses 6,119 mixed queries. The analysis combines functional, annotation, sequence, extended biological and family similarities as separate projections. Inputs overlap, including pathways, sequence-related descriptors and structural annotations. Individual contributions cannot be added. The direct baseline includes target-specific historical chemical neighbours and signed responses. The assay intervention adds a relational graph. Removing this graph leaves measurements in the chemical history.

| Paired change in MAP@10 | Estimate | Group-clustered 95% interval |
|---|---:|---:|
| Independent, five views versus chemistry | +.018296 | +.001878 to +.034714 |
| Independent, aligned versus reassigned | +.014976 | +.001640 to +.028313 |
| Joint, five views versus chemistry | +.026396 | +.002256 to +.050537 |
| Joint, aligned versus reassigned | +.024203 | +.006195 to +.042212 |
| Joint, historical assay graph on top of biology | −.002659 | −.009080 to +.003761 |
| Joint, all five versus function and annotation only | −.003968 | −.015453 to +.007518 |

The Joint gain over direct chemistry was positive in four omission roles (+.002757, +.037728, +.012258 and +.052601). The smallest estimate after omitting any one group was +.016833. Across five unlabelled library layouts it ranged from +.022458 to +.028616. Important subsets were the 2,278 queries with multiple actives (+.024004, +.007267 to +.040741), 6,119 with both signs (+.055915, +.002661 to +.109168) and 1,204 distant positives (+.086063, −.008504 to +.180630). The distant estimate remains particularly uncertain.

## A useful operating choice

With functional and annotation evidence and protein-informed contacts, increasing the cost of measured weak rivals eightfold gave .704465 MAP, 14,637 active and 6,743 weak returns. The otherwise matched equal-cost version gave .702734, 14,601 and 6,983. That is **36 additional actives and 240 fewer weak returns**, with mixed preference improving from .828356 to .834909. Against the absolute active-likelihood model in the same system, it yielded 35 fewer actives and 390 fewer weak observations. These comparisons illustrate why the choice of reference matters.

The highest observed score was .705225, with an absolute active receiver and a mixed sender. These are development findings from 12 input designs, four omitted roles and five objectives, with 408 policies including prior references per layout. The 240 fits never used a held role to construct training observations. The 95% intervals use paired group totals and a t multiplier. They are descriptive after repeated exploration. These later-only models investigate mechanisms. They are separate from the full original prediction benchmark.

[Protocol](../../../studies/biology/TOURNAMENT.md) · [Exact jobs](../../../studies/biology/competition.json) · [Summaries](summary.tsv) · [Paired tests](contrasts.tsv) · [Roles](roles.tsv) · [Subsets](subgroups.tsv) · [Layouts](allocation.tsv)
