# Established coverage under linked-group omissions

[Metrics](metrics.tsv) · [Fold summaries](folds.tsv) · [Paired effects](paired.tsv) · [Subgroups](subsets.tsv) · [Checksums](receipt.json)

These development tables evaluate the three established installations on the same molecular roster. A group is omitted from the model which issues its predictions. The records use frozen molecular inputs. Separate fresh-input tests check [software operation](../../../../docs/release-verification.json). The measurements here describe retrospective model comparisons.

## What changes in later predictions

Each of four held chemical roles forms one library. Decisions use the same 2,117-target axis. There are 18,323 later inputs, 14,631 positives and 6,119 with both measured signs. Average precision divides by all known actives on the evaluation axis, including those missed. The active and measured weak counts include all queries. An unmeasured target contributes to neither count.

| Configuration | MAP@10 | Active first | Weak first | Active in ten | Weak in ten |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent, full kernel | 0.671951 | 9,108 | 1,370 | 14,199 | 6,687 |
| Independent, Agreement | 0.675034 | 9,196 | 1,339 | 14,212 | 6,655 |
| Independent, Agreement Selective | 0.674788 | 9,196 | 1,339 | 14,193 | 6,387 |
| Joint, full kernel | 0.710858 | 9,751 | 1,577 | 14,687 | 7,109 |
| Joint, Agreement | 0.716624 | 9,858 | 1,522 | 14,748 | 7,014 |
| Joint, Agreement Selective | 0.716570 | 9,858 | 1,522 | 14,735 | 6,734 |

Unqualified methods use Balanced ordering. For Agreement, switching from Balanced to Selective preserves the first three positions. Among Joint predictions it removes 280 net measured weak returns at a cost of 13 net active returns. These are changes in total counts. The underlying sets of admitted and displaced proteins can be larger.

## The pooled historical comparison

The `pooled` view appends exactly the same 3,518 earlier predictions to every later procedure. A later model never contributes a vote to an earlier prediction. This makes 21,841 eligible queries, 18,149 positives and 6,480 mixed queries. Fourteen earlier and one later identity alerts stay out. The pooled comparison is distinct from both the 21,856-query historical Original benchmark and the 4,581-query reconstruction diagnostic.

| Installation | Independent MAP@10 | Joint MAP@10 | Joint active in ten | Joint weak in ten |
| --- | ---: | ---: | ---: | ---: |
| Full kernel | 0.678226 | 0.709592 | 18,583 | 7,453 |
| Equal average | 0.675950 | 0.710494 | 18,807 | 7,424 |
| Agreement | 0.680712 | 0.714240 | 18,644 | 7,358 |

The Agreement advantage over the kernel is +0.002485 for Independent Prediction (nominal paired group 95% interval +0.000702 to +0.004269) and +0.004648 for Joint Prediction (+0.001848 to +0.007449). The interval for Agreement minus the equal average in Joint Prediction extends from −0.000200 to +0.007692. The equal average recovers 163 more measured actives at ten, with 66 more weak returns. Choice of objective matters.

## Reading the records

The six main table names combine an installation (`kernel`, `average` or `agreement`) and strategy (`independent` or `joint`). A `_selective` suffix changes only the final screening step. The four other Agreement library arrangements describe sensitivity to library composition and size. See [the interaction study](../response_voting/agreement.tsv) for the corresponding kernel comparisons. The pairs use a difference of method minus reference. Lower weak counts are preferable. The `ap` row estimates the MAP@10 contrast, `pref` compares active and weak ordering, and `a1`, `a10`, `w1` and `w10` describe changes in returns per query. Group intervals describe fixed choices on reused development data. They omit selection uncertainty.

The full-kernel and average controls use previously issued, hash-verified orders. Agreement uses the replayed molecular outputs. For each batch the historical search is performed on the union of required masks. The unchanged 48-position selector sees only the requested entries. Small duplicated and reordered inputs have also been checked against separate searches. All four roles passed. Digests identify the files and grading software inside the private research archive.
