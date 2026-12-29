# Can a new library help when the model only knows earlier years?

The 2023 development cohort contains 32,666 debut molecules, including 25,379 with at least one measured active. The forests for this comparison stop at 2022. Both use the same historical data and four supervised tasks. Joint Prediction can draw on the supplied unlabelled structures during nomination and scoring. Both methods rank a 16-position list and return up to ten targets. These are separate development models, with their own candidate budgets and historical clock. Do not substitute these estimates for the original benchmark.

## Year omitted from training

| Outcome | Independent | Joint | Paired change | Nominal 95% interval |
|---|---:|---:|---:|---:|
| MAP@10, all 25,379 positive queries | .589119 | .603265 | +.014146 | +.004993 to +.023299 |
| MAP@10, 23,227 positives with new frameworks | .584268 | .598848 | +.014580 | +.004676 to +.024484 |
| MAP@10, 3,848 with multiple actives | .618338 | .644551 | +.026213 | +.002754 to +.049671 |
| MAP@10, 2,664 with both signs | .635552 | .658030 | +.022479 | −.011507 to +.056465 |
| Hit@1 | .545884 | .555893 | +.010008 | +.004200 to +.015816 |
| Hit@10 | .702746 | .715434 | +.012688 | +.009464 to +.015911 |
| Recall@10 | .691787 | .704313 | +.012526 | +.009365 to +.015687 |

Each MAP interval clusters by paper. For queries with several reports the assigned paper is the one reporting the lowest-index target. The 530 papers include 473 in the primary MAP comparison. Grouping by scaffold gives an interval of +.010491 to +.017802 and grouping by complete library gives +.009029 to +.019263. Seven libraries limit the precision of the latter sensitivity. The other rows use scaffold clusters. Each of the seven ordering policies improved MAP. Several policies share fitted outputs. The table uses the preference-based order. The framework counts omit the few molecules with no classifiable framework.

Across all 32,666 queries, the top position gained 254 active and 206 measured weak returns. At ten positions the differences were +330 active and +353 weak. These increases can occur together because many predictions lack a measurement. The result supports a retrieval benefit and leaves a clear need for better discrimination.

## Transfer to the later original development cohort

Using the complete historical training period, the same model family improved from .603696 to .627594 on the 14,631 positive queries in the later bank. The paired gain was .023899 [.015212, .032585]. With historical report context the gain was .027511 [.019188, .035835]. Comparing Joint models directly gives only +.001332 [−.001804, .004468] for adding those report features. The bigger Independent-to-Joint difference alone does not establish a report-context effect.

In the original transfer comparison, correct relations surpassed a reassignment by .004030 [.000685, .007375] in Joint Prediction. The change against leaving relations out was .001288 [−.001814, .004390]. In Independent Prediction the comparison against omission was +.003287 [.000641, .005934]. Treat these as local interventions. The [separate full-catalogue refits](../biology/README.md) test a broader biological mechanism.

[Calendar results](calendar.tsv) · [Subsequent results](subsequent.tsv) · [Forty learners](learners.tsv) · [Study reproduction](../../studies/ranking/study_v11/README.md)

The intervals describe variation under each grouping and omit development selection. Models, data and historical feature processing were developed retrospectively. Independent reserved evaluations remain closed.
