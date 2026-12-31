# Additional targets for known compounds

**AIGIS 1.2.0 · Phase XXIV · 31 December 2026**

[One-page report](AIGIS_1.2.0_Brief.pdf) · [Aggregate scores and paired intervals](additional-targets.csv) · [Workspace guide](../additional-targets.md) · [Other benchmarks](benchmark-comparison.md)

For **31 of 96 compounds**, the method used by Additional targets ranked a later active interaction first. Eligible Agreement did so for 16 compounds and the H specialist with refill for 27. The improvement over Agreement was clearer than the difference from H.

## What was measured?

This retrospective development study asked which previously unrecorded human targets would later have measured activity for a known compound. It used the **2,117 Established proteins**. The ordinary compound-overlap checks declined 214 of 215 Agreement inputs. The comparison therefore uses an adaptation of Agreement that admits recognised compounds and excludes ineligible targets before selection.

The replay started with 215 compounds from the permitted ChEMBL 34 population, each with earlier activity through 2023. A [ChEMBL 36](https://www.ebi.ac.uk/about/news/updates-from-data-resources/chembl-36/) follow-up used qualifying binding reports first available online in 2024. The release covered part of that year. Earlier disclosures identified during the date audit received no credit.

- **176 compounds** had a graded follow-up. The recorded pairs included 113 active and 140 weak interactions. Activity at or below 1 µM counted as active.
- **96 compounds** had at least one later active. They contribute to all ranking metrics, including when a method missed every active. Average precision at ten divides the sum of precision at each active rank by the smaller of ten and the number of later actives.
- **Pair counts** cover all 176 graded compounds. Among 1,760 predictions from method 24.7, 59 were active, 45 weak, one ambiguous and 1,655 unknown. Unknown outcomes cannot establish inactivity.

## Established catalogue results

| Ranking | MAP@10 | First hits / 96 | Hit@10 | Recall@10 | Active | Weak | Issued |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Filter Agreement after selecting ten | 0.22413 | 15 | 38.5% | 37.2% | 39 | 34 | 975 |
| Eligible Agreement | 0.25316 | 16 | 47.9% | 46.2% | 51 | 39 | 1,759 |
| H with external refill | 0.35421 | 27 | 53.1% | 52.4% | 55 | 47 | 1,760 |
| Aligned proteins | 0.38163 | 31 | 53.1% | 52.8% | 60 | 56 | 1,760 |
| Earlier profile method | 0.37687 | 32 | 54.2% | 53.8% | 61 | 47 | 1,760 |
| **Additional targets (24.7)** | **0.37642** | **31** | **53.1%** | **52.4%** | **59** | **45** | **1,760** |

**When to exclude known pairs.** Filtering a completed list left 785 vacancies. Applying exclusions before Agreement selected targets recovered 12 more active pairs. The MAP@10 gain was +0.02903 with a paired 95% interval from +0.00615 to +0.06166.

**What the profile added.** Against eligible Agreement, method 24.7 gained **+0.12326 MAP@10** (+48.7% relative), returned eight more active pairs and returned six more weak pairs. H retained eligible members of its original ten and filled vacancies from its other scores. Against that stronger comparator, 24.7 returned four more actives and two fewer weak pairs. Both methods had the same mean Recall@10.

| 24.7 minus comparator | MAP@10 difference | Paired 95% interval |
| --- | ---: | ---: |
| Eligible Agreement | +0.12326 | +0.05155 to +0.19949 |
| H with external refill | +0.02221 | -0.01754 to +0.06254 |
| Aligned proteins | -0.00521 | -0.06511 to +0.04257 |
| Earlier profile method | -0.00045 | -0.02306 to +0.02283 |

The 96 positive compounds formed 57 groups connected by chemical identity or shared source papers. Each bootstrap draw sampled the same groups for all methods with forecasts held fixed. The 24.7 contrasts used 8,000 bootstrap draws. The earlier filter comparison used 3,000. The interval against H includes zero. Aligned proteins scored slightly higher on MAP@10 but returned 11 more measured weak pairs.

## Scope and reproducibility

The replay held the evaluation cohort and historical exclusions in common. Candidate generation, features and fitting differed between methods. Restricting follow-up to primary articles with stricter assay criteria left just seven positive compounds. The broader study supports a development comparison against Agreement. It does not establish prospective novelty, superiority to H or performance for unfamiliar compounds.

The [v1.2.0 source](https://github.com/bokang-shi/AIGIS/tree/v1.2.0/src/aigis/release/discovery) implements the 24.7 scoring policy. The installed workspace uses a later history snapshot through nominal 2025 and additional registration exclusions. The historical replay used evidence through 2023. The [release checks](../inference-performance.md#additional-targets-in-120) compare software outputs. Neither the Reviewed catalogue nor measured-panel Joint Prediction was evaluated by this table.

The CSV gives all eight original aggregate rows, including the nearest-analogue and graph controls. Differences use unrounded values. Positive differences favour 24.7. Full replay requires separately provisioned data and models. Independent evaluation reserves remain closed.
