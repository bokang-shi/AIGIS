# AIGIS molecular evidence and historical transfer · 29 December 2026

This fourth ranking snapshot separates direct retrieval, conditional response, historical transfer and target reporting rates. None of these models replaces a production component. These are development results. All intervals are paired nominal 95% cluster intervals, without a correction for exploring alternatives.

## Direct retrieval

Five molecular graph models and nine ligand–receptor interaction models used the same 440,770 historical ligands and 690,658 measured pairs, including 453,651 actives, 237,007 weak interactions and 536,213 numeric observations. The latest known training year was 2023. The same cross-cohort alias screen excludes 13 historical donor identities. The experiment preserves all prior roles and vetoes. The models predict directly across 2,117 eligible receptors. The later development screen has 18,323 queries and 14,631 with an active label. It differs from the original 21,856-query composite benchmark.

[Direct forecasts](molecular_retrieval.tsv) and [fit manifest](molecular_issues.tsv) compare each arm with the first reference in its family. Delta is always the reference minus the named arm. MAP@10 uses positive queries. Active and weak counts in these tables are means per submitted query. Novelty is the archived nearest-chemical score, below .40 for distant and at least .60 for near. The outside result excludes chemical groups 2, 7 and 27.

* The graph model tracks directed bond messages, descriptor and pharmacophore features, and five packed fingerprints. Receptor inputs combine identity parameters, annotations, sequence, domain and local language embeddings. At epoch 19 the combined head gives .54565 versus .53788 without receptor descriptors, +.0078 [−.001, .016]. Removing graph messages gives a larger, more precisely estimated difference of +.0149 [.004, .025]. On distant chemistry, the descriptor increment is +.0216 [.007, .037] compared with omission and +.0041 [−.019, .027] compared with matched receptor reassignment. The evidence for correct alignment is weaker than the evidence for providing these features.
* At epoch 12, the graph model without packed bitsets yields .55126, including .25090 on distant queries. The corresponding complete model yields .54734 and .19668. Removing bitsets changes model capacity and input composition. The .05422 estimated gain on distant queries has interval [−.00441, .11285]. It warrants testing graph-only nomination on unfamiliar compounds. At epoch 19 its combined head reaches .55456 overall and .25416 on distant queries, a .06097 gain [−.00677, .12871] over the corresponding full model on distant queries. The graph model keeps its other descriptors and pharmacophore features.
* The interaction model projects five chemical and four receptor evidence views and learns attention between them. Its initial positive head gives .50532 compared with .49344 after removing receptor descriptors, +.0119 [.001, .023]. The contribution above reassignment is +.0031 [−.007, .013]. Its subsequent cross-attention correction initially worsens retrieval. A larger 320-wide fit reaches .52134 on the initial positive head. It also changes seed, duration, hard-negative budget and loss weights. The difference is not a pure capacity effect.

All omission arms retain historical pharmacology and learned receptor identities unless explicitly removed. These are matched descriptor comparisons within the stated modules. They do not establish an end-to-end biology-off result.

## Conditional pharmacology

[Within-ligand comparisons](conditional_activity.tsv) use an identical frozen panel of at most 50 nominations per ligand from the previous predictor. The scorer receives no response for that ligand. Duplicated targets count once. Active and measured weak labels form 6,853 pairs from 4,719 ligands in 190 chemical groups. The analysis averages correctness over pairs per ligand, then equally across ligands. A tie scores one half. A lower conditional error does not guarantee improved retrieval.

The larger interaction model correctly orders .82294 by sign and .82504 when adding half the potency score. The first fit gives .79314 by sign, compared with .73449 without receptor descriptors, .76696 with reassignment and .79666 without the cross-attention correction. On 1,355 kinase-positive ligands, .7435 with alignment exceeds the no-descriptor result by .1358 [.0172, .2544]. Removing sign, potency and related losses leaves those auxiliary outputs without their intended supervision, so their degraded performance is descriptive only.

## Ligand-specific reversals

[Reversal results](reversals.tsv) · [Ordinary selectivity](selectivity.tsv)

A reversal requires different compounds preferring opposite members of the same unordered receptor pair in the same held role. The assay version additionally matches study, endpoint class and source. The core version also restricts the chemical series. Scores report area under the receiver operating curve within each informative stratum. A constant receptor preference receives .5. The intervals cluster by unordered receptor pair. The historical protein and family masks are applied to the eligible donors of these historical refits. No reserved benchmark labels are used.

In the both-protein holdout, the assay-matched subset has 456 ligands, 535 measured pair observations, 758 cross-ligand contrasts and 45 distinct receptor pairs. The score weighted by the number of molecule observations in each stratum is .6030 with local features versus .4813 with matched random regions. The difference of +.1218 [−.0097, .2532] remains +.0911 after dropping the largest receptor-pair cluster. The equal-stratum difference is smaller at +.0526 [−.0470, .1521]. The wider ordinary holdout gives .4821 versus .4685 on 2,412 ligands. This is a conditional lead. The family holdout does not settle it. On 779 ligands with both families held, the assay-matched contrast is .5319 versus .5049, +.0270 [−.0600, .1140]. With one family held, 1,089 ligands give .5672 versus .5083, +.0588 [−.0498, .1674].

## Forecasting the changing target mix

[Rolling historical tests](historical_turnover.tsv) · [Calendar model inputs and output hashes](calendar_fits.tsv) · [Development transfer](trend_transfer.tsv)

The historical panel contains 782,073 concordant document, entity, target and endpoint records. This is a different statistical unit from the ligand–target table above. A two-year forecast uses only outcome windows closing by the forecast origin, under the fixed retrospective catalogue and donor screen. Four disjoint test windows cover 2016–2023. The patent subset has only two evaluable windows because 2013–2015 contains no eligible patent activity. Cross-entropy is in natural log units and lower is better.

A per-target forecast using that target’s own reporting history reduces mean active-target cross-entropy from 6.5781 for historical frequencies and 6.4759 for the blended recency baseline to 6.3328. The mean share captured by the top 100 targets is .5134 versus .5140 for recency. Adding aligned protein similarities gives 6.3280, and reassignment gives 6.3199. Forecast gains over the historical prior are supported in this diagnostic. A distinct biological advantage is not established.

Returning these forecasts directly to the strongest original slates brings little benefit. An activity-count forecast increases Independent Prediction from .776780 to .776922 while reordering the suffix of 17,258 lists. None of the 264 tested leader interventions in this family improves the best Independent score. Maintain study-demand features for calibrated comparisons and leave the direct replacement rule out of the working predictor.

## Reproduction

Run `evidence_v4_22.py` against the private aggregate results to regenerate the tables. [Source and input hashes](evidence.json) identify the reader, assays, forecasts and analysis programs. No molecular inputs, per-query predictions, large checkpoints or access details are distributed here. All selected comparisons remain exploratory.
