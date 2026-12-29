# Phase XVIII development evidence

All figures use existing development screens. Models and policies were selected adaptively. The independent evaluations remain closed. MAP@10, Hit@1 and Recall@10 average queries with a measured active. Active and weak counts include every eligible query. An unmeasured interaction has no observed sign.

## Original fixed catalogue

The 21,856 molecules include 18,164 positive queries. Each of the ten distinct outputs must be eligible under the original 2,117-target mask. The earlier 3,532 rows and later 18,324 rows have different dated evidence. The [exact keys](config/fixed.json) use later plus earlier order.

| Independent Prediction | MAP@10 | Hit@1 | Recall@10 | Active / weak at ten |
|---|---:|---:|---:|---:|
| Production adapt_views | .75192544 | .713059 | .851208 | 19,363 / 7,723 |
| Later change only | .75779231 | .720766 | .855666 | 19,476 / 7,802 |
| Highest pooled score | .75829144 | .720876 | .856286 | 19,495 / 7,819 |
| Protect first five | .75812146 | .720876 | .855348 | 19,466 / 7,584 |
| Balanced admission | .75800309 | .720821 | .855137 | 19,460 / 7,529 |

Balanced gains .006078 MAP over production, paired 95% interval +.003185 to +.008970. A group sign sensitivity with 8,192 draws and a joint maximum over 176 later variants, 49 earlier variants and five endpoints gave p = .0114 for MAP. The other four endpoints did not survive this adjustment. Both leading configurations place 1,516 weak pairs first against 1,511 under production. The .80 objective remains open.

A direct intervention on historical study evidence changed 10,773 tail priorities but no final top tens. Removing the entire study signal lowered later MAP from .740719 to .736633. In the archived later common-panel comparison, a separate two-bank review scored .742965 versus PPB4 active maximum .415961 and PPB3 mean .400949 over 18,323 queries. Training resources differ. The review also returned more measured weak pairs.

## Full reviewed catalogue

The reviewed 2026_04 axis has 20,429 human accessions, 20,351 distinct sequences and 17,800 accessions outside the legacy axis. The benchmark still uses the old mask. The historical assay bank has 1,593 directly measured proteins. Unfamiliar means outside that bank even when a protein has structural contacts, annotation or subsequent observations.

| Through-2023 evidence on 2024-25 | Established MAP | Unfamiliar MAP | Unfamiliar active / weak | Active proteins of 19 |
|---|---:|---:|---:|---:|
| Independent Prediction, protected | .63097 | .27051 | 861 / 190 | 6 |
| Independent Prediction, balanced union | .63015 | .30063 | 914 / 248 | 6 |
| Independent Prediction, early positions | .61081 | .33237 | 968 / 252 | 6 |
| Joint Prediction, agreement | .64856 | .33651 | 1,028 / 243 | 8 |
| Joint Prediction, broad peers | .63454 | .38355 | 1,143 / 314 | 8 |
| Joint Prediction, fixed background | .63454 | .38774 | 1,158 / 315 | 8 |

The two panels contain 45,100 and 2,651 queries, including 38,046 and 1,930 positive queries. Among 12 proteins without linked prior measurement or contact evidence in the screened resources, the five principal policies recovered 0 of 292 active pairs on novel chemistry. The historical rates option stabilises the library background. Gains concentrate on a few series.

In a separate mixed competition, held-protein MAP rose from .07496 to .10304, while held-only MAP dropped from .08429 to .06263. Earlier held positions restored .08366 and yielded .09775 mixed. Held-family mixed MAP rose from .03421 to .04766, with substantial sensitivity to one target. Use the [aggregate tables](evidence/aggregate.json) for both views.

## Annual update and pharmacology

The 2024 training roster uses 22,294 queries with seven grouped exclusions. The strict 2025 panel has 21,470 established and 471 originally unfamiliar molecules, with 17,884 and 282 positive queries. The same policy applies to all rows. The indicator for reporting population is never a routing input.

| 2025 option | Established MAP | Unfamiliar MAP | Established active / weak at ten |
|---|---:|---:|---:|
| Through 2023 | .62927 | .35201 | 13,715 / 2,694 |
| Protected refresh | .67462 | .43995 | 14,504 / 2,534 |
| Independent recovery | .67988 | .43995 | 14,661 / 2,526 |
| Independent balanced | .67803 | .43995 | 14,597 / 2,412 |
| Joint consensus, corrected | .68437 | .45772 | 14,712 / 2,453 |
| Joint tail, corrected | .68107 | .45464 | 14,788 / 2,568 |
| Spaced consensus, feature replay | .69244 | .45772 | 14,854 / 2,473 |
| Three partitions, feature replay | .69254 | .45772 | 14,903 / 2,491 |

The annual refresh gain on established targets was +.04535 [+.00561, +.10257]. On the 210 positive queries for originally unfamiliar proteins still without new measurements, MAP fell from .26619 to .25746. All 25 added unfamiliar active hits in the protected Joint tail came from one patent series.

Historical sign information raised active-versus-weak AUROC from .67758 to .71855 on 18,114 measured candidates. Across the earlier 2019, 2021 and 2023 screens the pooled conditional ranking gained .01607 MAP, but only .00084 against the matched sign expectation. Exact assay signs are valuable in some settings. Exposure and selection explain much of the ranking gain.

## Outstanding claims

- The corrected peer tie rule uses discrete addresses. It supersedes the .68440 prototype. The 24-input raw fixture matched 1,200 positions. The independent four-input submission matched all 120 applicable positions.
- The optional adapter matched 1,316,460 positions across six saved-feature lists. Spaced consensus versus corrected consensus gains .00806 [+.00284, +.01375], adjusted p = .0267 over 64 follow-ups. The three-partition change is +.00817 [+.00214, +.01494], adjusted p = .148. The incremental effect of diversity alone is uncertain. Keep first-position weak costs visible.
- Wider Independent retrieval with a protected first five and density ranking gave .68141, with 132 more actives and 63 fewer weak pairs than signed recovery. With the same weights, widening versus the short pool cost 17 actives and removed 162 weak pairs. Assay coverage and final ranking remain separate endpoints.
- BioSNAP double-cold AUROC improved from .82122 to .82526 with six favourable allocations. A later variant reached .82531. BindingDB local context reached .66519 versus .66404 with a paired difference spanning zero and slightly lower average precision. Retain the primary comparator. Allocations reuse records.
