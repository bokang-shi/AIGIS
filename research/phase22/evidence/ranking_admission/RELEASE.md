# Joint Prediction on the original benchmark · 29 December 2026

This sixth ranking study adds a community model to the archived Joint Prediction orders. The coverage policy reaches **.822077 MAP@10**. The balanced policy scores **.822068** and excludes another **146 measured weak associations** at a cost of one retrieved active. Both are development experiments. Production and reserved evaluations are unchanged.

## What changed

| Joint policy | MAP@10 | Hit@1 | Recall@10 | Active at ten | Weak at ten | Active–weak concordance |
|---|---:|---:|---:|---:|---:|---:|
| Original | .811315 | .789584 | .885336 | 20,222 | 8,543 | .876623 |
| Prior, 22 distinct AtomPair neighbours | .821891 | .800815 | .893759 | 20,408 | 8,383 | .893949 |
| Prior plus coverage | .822077 | .800815 | .894970 | 20,431 | 8,373 | .894014 |
| Prior plus balanced exchanges | .822068 | .800815 | .894924 | 20,430 | 8,227 | .894091 |

The original benchmark has 21,856 submissions, 18,164 positive queries and 6,481 queries with both active and measured weak labels. MAP@10, Hit@1 and Recall@10 use positive queries. Concordance uses the mixed subset, giving half credit when neither target is retrieved. Association counts use every submission. The 3,532 earlier forecasts and the excluded later row 15,874 are unchanged. Four separate later libraries contain 4,580–4,582 submitted rows each and 4,321–4,432 distinct owners. Duplicate representations cannot vote for themselves.

| Contrast | ΔMAP@10 [nominal 95% interval] | Δ active / weak at 1 | Δ active / weak at 10 |
|---|---:|---:|---:|
| Coverage vs original | +.010762 [−.007474, .028998] | +204 / 0 | +209 / −170 |
| Balanced vs original | +.010753 [−.007484, .028989] | +204 / 0 | +208 / −316 |
| Coverage vs prior | +.000186 [−.000036, .000408] | 0 / 0 | +23 / −10 |
| Balanced vs prior | +.000177 [−.000050, .000404] | 0 / 0 | +22 / −156 |

The balanced policy adds 218 active and removes 10 active associations compared with the original. It adds 10 weak and removes 326 weak associations. Its weak-return difference per submitted query is −.01446 [−.02742, −.00150]. Against the prior alone, it adds 31 and removes 9 active associations, with 11 weak added and 167 removed. Of the 31 new actives, 15 have 26–100 historical observations and 13 have 101–500. Of the 167 weak removals, 166 have over 500.

**The largest MAP change remains concentrated.** One chemical group accounts for 182 of the 218 active additions. Excluding every later chemical group with a P10721-positive example leaves 14,386 positives. The balanced gain there is +.001754 [−.000603, .004112] over the original and +.000245 [−.000038, .000529] over the prior. The main evidence for the new exchange is its active and weak trade-off. Intervals use paired chemical-group clusters, conditional on the four submitted libraries. The full MAP analysis has 3,407 such clusters. Cross-group interactions within a library, development selection and multiple policy comparisons limit inference to new libraries.

## How the model works

The prior uses the existing Joint order with signed challenges endorsed by 22 distinct AtomPair neighbours, a W-informed weak-return filter and the historical co-activity routine. The new step takes a separate shortlist of 28 candidate targets per query. Sixteen are personal nominees from nested predictions, six come from chemical peers, and six from an independently trained molecular graph model. Each held role receives four LightGBM forecasts trained from the other three roles. They estimate an observed active, an active contribution scaled by the positive count, any measured response, and a measured weak response. No measured labels, paper identity or evaluation-group ID enter the query scoring input.

* The coverage rule considers up to four exchanges at positions 4–10. A challenger must improve both the expected value and the conditional active fraction. A position without a posterior cannot be displaced.
* The balanced rule adds one further proposal at positions 6–10. It must beat a weak-penalized forecast, improve conditional preference and have a lower estimated weak probability. A displaced candidate cannot re-enter. The original first three positions remain unchanged in both variants.

In a matched refit, one learner sees personal evidence, the historical 12-owner peer features, historical receptor priors and the same 28 targets. The other also sees alternative edges, reciprocal chemical neighbourhoods, multiscale Louvain communities and full-library background rates. Standalone geometric scoring rises from .735203 to .744069 on the composite. Among 14,631 eligible later positives, the gain is +.011007 [.005633, .016381] and +.008115 after excluding the three largest contributing chemical groups. Both standalone scores are below the existing predictor. This comparison isolates additional context features at fixed nomination, with community-dependent nomination shared by both arms.

## Reproduction and scope

The standalone decision function in `portable/community_admission22.py` requires the ordered 28-target panel and four posterior arrays on the same axis. It reproduced all four selected 12- and 22-owner policies on all 18,323 eligible receivers. Reordering the supplied forecast rows, changing to 17 blocks, and excluding 4,542 rows respected the same decisions. These checks follow upstream scoring and do not imply that rebuilding a smaller library would give identical peer information. Native end-to-end inference remains to be assessed.

The initial diagnostic single-swap routine could choose the first position if no suffix entry had a score. The protected implementation checks availability and eligibility of the displaced slot before every change. A synthetic empty-suffix regression and an exact prefix assertion passed. The first affected diagnostic was never included in ranking releases 1–5. This release uses protected orders throughout. The separate direct-score comparison uses no exchanges.

With the private nested posterior, molecular graph and series inputs, run `village22.py`, `village_fit22.py robust local deep rare`, `village_issue22.py robust local deep rare` and `village_grade22.py robust local deep rare` for the standalone comparison. Use `village_register22.py`, `village_record22.py`, `community_replay22.py` and `evidence_v6_22.py` for the protected orders and audit. Candidate and label hashes, per-role forest hashes, analysis programs and score hashes identify this release. Each score-order digest covers C-contiguous little-endian int16 target IDs with ten columns.

[Scores and order digests](scores.tsv) · [Paired contrasts](contrasts.tsv) · [Metric uncertainty](estimates.tsv) · [Subgroups](strata.tsv) · [Added and removed contacts](changes.tsv) · [Context refit](context.tsv) · [Library sizes](libraries.tsv) · [Learner digests](learners.tsv) · [Provenance](evidence.json)

In the tables, `joint` is the original system. `atom__prior` and `old__prior` are the 22- and 12-owner signed comparators. The selected 22-owner rows are `atom__primary_coverage` and `atom__primary_secondary`. The latter is the balanced policy. The remaining rows document exploratory alternatives including the matched historical-context learner and ensemble variants.
