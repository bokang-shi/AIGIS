# Which parts of the historical graph help predict a held protein?

A predictor using only the training interaction graph and two similarity kernels recovered **1,590 reports in 1,629 calls**, 50 more than historical Komet. At its own validation threshold, it recovered 308 more reports in 327 additional calls. Its precision was 0.00058 lower. The most robust signal concerns which ligand and receptor were paired in the training network. Longer walks contributed much less once direct support was available.

This is development evidence from the previously examined F5 BioSNAP held-protein panel. Each of the 5,340 records is a candidate pair. There are 2,578 reports and 2,762 sampled nonreports, 436 proteins and 2,882 molecular connectivities. A sampled nonreport has unknown biochemical activity. A call here means selecting one of those candidate pairs. These scores do not rank all proteins per drug or estimate a probability of measured binding. No production predictor uses this study.

## 1. Workload and discrimination

All models use the same original training roster of 19,375 pairs. The graph variants impose additional omissions for each receiving protein and calibration donor. The historical Komet comparator uses its own full training procedure. Features, effective bank sizes and computational budgets differ. See the separate matched-bank study for equal-count comparisons. None of the graph models consumes Komet predictions.

For each thresholded model use the highest complete-tie score attaining maximum Matthews correlation coefficient (MCC) on 2,768 validation records. Apply it unchanged to the exposed development panel. The three columns on the right instead rank the same 5,340 pairs at equal numbers of calls. A tied group crossing a budget receives proportional weight. The historical Komet threshold issued 1,629 calls. That number fixes a retrospective workload comparison and is not the validation objective.

| Model | AUROC | AP | Calls | Reports | Precision | Recall | Reports at 1,629 | At 1,842 | At 2,338 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical Komet | .87397 | .89391 | 1,629 | 1,540 | .94537 | .59736 | 1,540 | 1,684 | 1,934 |
| Earlier B correction `B_both_full` | .92133 | .93055 | 1,842 | 1,748 | .94897 | .67804 | 1,565 | 1,748 | 2,056 |
| Reciprocal `support` | .93144 | .93753 | 2,206 | 2,006 | .90934 | .77812 | 1,580 | 1,753 | 2,084 |
| Graph, two scopes `graph` | .91989 | .92949 | 2,286 | 2,029 | .88758 | .78704 | 1,584 | 1,737 | 2,048 |
| Graph and walks `graph_walk` | .92663 | .93509 | 1,956 | 1,848 | .94479 | .71683 | 1,590 | 1,764 | 2,069 |
| Reciprocal and graph `dual` | .93313 | .93931 | 2,120 | 1,968 | .92830 | .76338 | 1,584 | 1,761 | 2,088 |
| Reciprocal, graph and walks `dual_walk` | .93471 | .94026 | 2,131 | 1,977 | .92773 | .76687 | 1,583 | 1,765 | 2,076 |

[Degree-adjusted models](degree/public/summary.tsv) · [Path scores and thresholds](paths/public/summary.tsv) · [Probability diagnostics](paths/public/calibration.tsv) · [Coverage and risk](paths/public/selective_coverage.tsv) · [Chemical novelty](paths/public/novelty.tsv)

**Interpretation.** At the Komet workload, graph and walks gives precision 1,590/1,629 = .97606 versus .94537. The threshold comparison answers a different question. With both validation cutoffs fixed, its difference in precision is −.00058 [−.02276, +.02214] and its recall difference is +.11947 [+.07813, +.16724]. Estimating both cutoffs again within each draw gives wider intervals of [−.09148, +.02995] and [+.06297, +.26127]. These do not establish superior precision at the ordinary cutoff.

## 2. What changed after accounting for search?

The 73 distinct alternatives cover the degree, path and consensus score sets. The same rule may occur under more than one study identifier. Equality requires agreement of the score vector and decisions. The scan uses 4,096 shared draws that resample molecular connectivity and protein independently, multiply their multiplicities and reuse the same weights for both methods. The two endpoint-specific simultaneous bands each use the 95th percentile of the maximum absolute centred, scaled difference across the 73 alternatives. They account for this panel of alternatives only. Prior research and subsequent strategy choices still motivate an independent evaluation.

| Against historical Komet | Difference | Paired 95% interval | Simultaneous 95% band |
|---|---:|---:|---:|
| `graph_walk` AUROC | +.05266 | [.03520, .07433] | [.02428, .08103] |
| `dual_walk` AUROC | +.06074 | [.04271, .08346] | [.03122, .09025] |
| `graph_walk` reports at 1,629 | +50 | [6.53, 120.99] | [−43.38, 143.38] |
| `dual_walk` reports at 1,629 | +43 | [2.97, 132.18] | [−62.41, 148.41] |

The AUROC advantage survives this check. The numerical advantage at 1,629 calls is promising but imprecise after accounting for search. The separate thresholds-and-workloads analysis uses its own shared resamples and gives +50 [6.10, 118.92], +80 [23.00, 148.90] and +135 [66.30, 187.89] reports for `graph_walk` at the three budgets.

[Deduplicated scores](paths/selection/unique.tsv) · [Paired effects](paths/selection/paired.tsv) · [Simultaneous bands](paths/selection/simultaneous.tsv) · [Cutoff and budget effects](paths/intervals/crossed.tsv)

## 3. Where does the signal come from?

Compare the observed network to a separate refit after moving receptor endpoints within outcome layers. This preserves each endpoint's degree by label. The simple shuffle allows repeat edges and cross-layer collisions. The constrained swap freezes repeated connectivity–receptor keys, rejects new occupied cells in either layer and preserves each raw ligand's degree. Three independently seeded chains run for 20 sweeps. Each chain moves all eligible slots at least once. Final report-edge turnover is about 92% across the overlapping training references and about 69% at the largest receptors. Sampled-edge turnover exceeds 99%. These diagnostics test mobility and do not establish perfect mixing.

For each of 25 references and each layer, build projected support from a chemical kernel and a protein kernel. Direct support uses the paired similarity mass and its excess above the expected mass under endpoint reassignment. Walks add length-three and length-five paths through the normalized graph. The original graph-plus-walk and reciprocal-plus-walk controls retain direct support and one-step path fields and change only the longer paths. Each comparison below uses the mean scores of the three refitted alternatives. The intervals in this table account for all 23 swap contrasts for the indicated endpoint.

| True graph minus controlled exchange | Δ AUROC [simultaneous 95%] | Δ reports at 1,629 [simultaneous 95%] |
|---|---:|---:|
| Direct pairing, `graph_one` | +.09213 [.05615, .12811] | +263 [94.73, 431.27] |
| Longer paths with graph | +.00390 [−.00071, .00851] | +2 [−19.07, 23.07] |
| Longer paths with reciprocal evidence and graph | +.00174 [−.00068, .00415] | +3 [−11.44, 17.44] |

The primary earlier `dual` versus `null` comparison retains historical support and other evidence. At the same 1,629 calls that narrower intervention produced **one fewer** report with the aligned version. Strong stand-alone graph signal can therefore duplicate evidence in a larger model. The exchange changes which pairs appear in training. Its effect combines the observed pattern of candidate selection and the allocation of outcomes. It does not measure the value of all biological evidence. The separate double-cold fixed-table study tests that distinction directly.

[Controlled exchanges](swap/public/summary.tsv) · [All 23 paired effects](swap/intervals/paired.tsv) · [Simultaneous bands](swap/intervals/simultaneous.tsv) · [Turnover](swap/diagnostics/turnover.tsv) · [Across-chain distances](swap/diagnostics/chain_distances.tsv) · [Free reassignments](paths/movement/pooled.tsv) · [Marginal-only effect](degree/intervals/crossed.tsv)

## 4. Remove exact chemical overlap as well

In a second protocol, omit both receiver and donor molecular-connectivity groups from every reference and omit the receiving connectivity group from calibration. The matched control draws equal numbers from each receptor and class without requiring molecular exclusion. Keep the receiving panel unchanged. The analysis uses 125 receiver cells and 250 reusable bank pairs. The thinned warm references contain the receiving connectivity in 125,058 of 170,880 receiving positions. The strict references contain none. Structural similarity to different molecules remains available. These conditions address exact connectivity, and do not guarantee scaffold disjointness.

| Graph condition | AUROC | AP | Reports at 1,629 |
|---|---:|---:|---:|
| Matched warm `warm_joint` | .90570 | .91600 | 1,553 |
| Exact molecule and receptor exclusions `cold_joint` | .86694 | .87454 | 1,474 |
| Same strict exclusions, edges reassigned `cold_rewired` | .76928 | .76492 | 1,236 |
| Strict, reports only `cold_reports` | .86393 | .87259 | 1,479 |
| Strict, sampled edges only `cold_sampled` | .73401 | .72341 | 1,221 |

Removing exact connectivity reduces AUROC by .03876 [−.06238, −.01514] in the simultaneous analysis. The strict graph still gains .09766 [.05140, .14391] AUROC and 238 [65.31, 410.69] reports over reassignment. The bands cover 37 within-study contrasts per metric. The reassignment here allows multiplicity. This is a controlled mechanism analysis on modified training banks. Historical Komet did not undergo these additional exclusions. The `joint` suffix in these field names means both outcome layers are available in the model. It has no connection to the AIGIS Joint Prediction mode for chemical libraries.

[Exact omissions](cold/diagnostics/exposure.tsv) · [Conditions](cold/public/summary.tsv) · [Uncertainty](cold/intervals/paired.tsv) · [Simultaneous bands](cold/intervals/simultaneous.tsv)

## 5. Can validation choose a high-precision pool?

The selector required at least the original anchor's validation recall and MCC and no higher Brier score. It then maximised the tenth percentile of validation precision over 1,024 crossed resamples with re-estimated cutoffs. For B it selected `B_rank_lower`. On the development panel it recovered 1,975 reports in 2,156 calls. Relative to the anchor it gained .08805 recall [.05429, .12824] and .00863 AUROC [.00332, .01531], while losing .03292 precision [−.05067, −.01942]. At the same 1,629 calls it gained 12 reports [−8.10, 24.34]. These paired intervals condition on the selected policy. The validation rule did not preserve high precision on this panel. The alternate assignment selected `A_dual_odds` with development precision .91616 and recall .76726. Taking raw validation precision as the criterion instead retained the anchor in both assignments.

[Validation candidates](consensus/public/validation.tsv) · [Selected rules](consensus/public/selected.tsv) · [Conditional intervals](consensus/intervals/paired.tsv) · [All candidates](consensus/public/summary.tsv)

## 6. Scope, cost and next test

The four scheduled 20-core CPU fits used 750 degree models, 1,575 path models, 6,750 exact-omission models and 1,650 collision-limited models. The corresponding recorded run durations were 111.0, 187.8, 477.6 and 546.3 seconds. These times omit queueing and separate analysis. The 10,725 estimators include omissions, controls and repeated starts. They are not independent statistical observations. A separate CPU/GPU comparison of an earlier Komet reference verified identical assignments and observed different numerical predictions. For the control with seed 7,931, 8,108 predictions had rank correlation .99270 and 80 margin-sign changes. This diagnostic used no held outcomes. It does not score alternative GPU results.

For a future independent test, freeze both one screening budget and the operating threshold. Carry the graph-only model as a mechanistic reference and the combined reciprocal model as an ordering candidate. Benchmark each against the high-precision B correction. The incremental longer-path effect and the validation selector give weak grounds for promoting either as a general precision improvement.

[CPU/GPU drift](portability/drift.tsv) · [Verification manifest](manifest.json)

## Which receptors gain at a common budget?

The [receptor similarity analysis](../distance/README.md) compares both fixed local call counts and one budget shared across similarity bands. With 175 calls in the least similar band, the graph retrieved 143 reports versus 118 for historical Komet. At eight calls both returned eight. The equal-budget 25-report lead has a positive nominal interval, while the simultaneous interval across 126 comparisons spans zero. At a single global budget, more of the calls go to unfamiliar receptors.
