# Where do the additional held-protein reports come from?

The relative weakness of historical Komet was largest in the **least similar receptor group**. Komet's validation threshold was very selective there. It called only eight pairs and all eight were database reports. The graph model recovered 143 reports from 175 calls. The model combining the graph with reciprocal scores recovered 175 from 218. Equal subgroup budgets still favoured the graph models at 175 and 422 calls, although the intervals widen considerably after allowing for the many comparisons.

This exploratory supplement uses the previously reviewed BioSNAP F5 pair panel. It compares 2,578 reports with 2,762 sampled nonreports across 436 held proteins. Unreported pairs have unknown biochemical activity. The methods share the official training roster, validation records and candidate pairs. They use different features, omission banks and fitting resources. Neither graph method consumes Komet scores. No model or threshold was refitted here. No reserved data were used.

## Receptor similarity and equal opportunities

For each receptor take the maximum historical similarity to a training receptor. The locked kernel adds 0.55 times normalised local alignment, 0.30 times domain similarity and 0.15 times the stored sequence kernel. The original `affinity` field names this similarity, not measured binding affinity. Use the existing groups below .15, from .15 to below .45, and at least .45. The lowest contains 1,384 pairs, 155 proteins, 1,144 molecular connectivity groups and 390 reports. Its outcomes had been inspected when this follow-up was chosen.

| Lowest similarity | AUROC | AP | Reports / calls at own threshold | Recall | At 8 calls | At 175 | At 422 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical Komet | .73345 | .56552 | 8 / 8 | .02051 | 8 | 118 | 225 |
| Earlier correction `B_both_full` | .81037 | .68447 | 124 / 148 | .31795 | 8 | 143 | 241 |
| Graph and walks `graph_walk` | .83098 | .70196 | 143 / 175 | .36667 | 8 | 143 | 249 |
| Reciprocal and graph `dual_walk` | .84475 | .72512 | 175 / 218 | .44872 | 8 | 150 | 257 |

Each model's global threshold was previously chosen by maximising validation Matthews correlation, using complete ties. The first two equal budgets are the subgroup call counts from the Komet and graph thresholds. The third is the group's proportional share of 1,629 calls over the 5,340 candidates. These are retrospective workloads. Fractional inclusion is allowed only within a score tie crossing the cutoff.

At 175 local calls `graph_walk` recovered 25 additional reports [2.21, 47.64] and `dual_walk` recovered 32 [11.34, 52.83] over Komet. The corresponding AUROC differences were +.09754 [.03455, .16510] and +.11131 [.04947, .18077]. These are nominal paired 95% intervals. Simultaneous 126-comparison bands include zero at this workload and for AUROC. At the original separate cutoffs, recall differences of +.34615 and +.42821 remained positive in the broader bands, [.08092, .61139] and [.13000, .72641]. That comparison includes the additional calls.

Omitting each of the 155 low-similarity proteins in turn and reranking leaves the `graph_walk` advantage at 175 calls between 20 and 27 reports. For `dual_walk` the range is 28 to 33. This sensitivity excludes dependence on any one protein alone. The omissions strongly overlap. They are not 155 independent trials.

## What changes at one global budget?

At 1,629 total calls the graph model returned 1,590 reports against 1,540. Its largest regional gain reflected a redistribution of opportunities. Across the whole panel, improved ordering within the three groups accounted for the net gain.

| Similarity | Komet reports / calls | Graph reports / calls | Net reports | Within-group ordering | Call allocation |
|---|---:|---:|---:|---:|---:|
| Below .15 | 8 / 8 | 83 / 86 | +75 | +9.5 | +65.5 |
| .15 to below .45 | 379 / 406 | 417 / 437 | +38 | +15.5 | +22.5 |
| .45 or above | 1,153 / 1,215 | 1,090 / 1,106 | −63 | +27.5 | −90.5 |
| Total | 1,540 / 1,629 | 1,590 / 1,629 | **+50** | **+52.5** | **−2.5** |

Keep Komet's group counts of 8, 406 and 1,215. The graph model retrieves 8, 391 and 1,185 reports, a gain of 44. Keep the graph model's counts of 86, 437 and 1,106. Komet retrieves 64, 398 and 1,067 for 1,529 in total, giving a graph gain of 61. The average of 44 and 61 is 52.5. Average the allocation change under both fixed rankings to recover −2.5. The sum recovers the observed 50. The ordering term is positive under both allocations. This accounting is descriptive. It cannot isolate a single feature's causal contribution.

## Uncertainty and limitations

The [score table](scores.tsv) records every budget and all four within-group rankings under each method's allocation. `at_NAME` holds NAME's observed allocation fixed, even when evaluating another ranking. `local_reference` uses Komet's validation-threshold counts. `local_graph` uses the graph threshold's counts. `local_proportional` allocates 1,629 calls by largest remainder in proportion to subgroup size, giving 422, 488 and 719. Threshold and ordinary global-budget effects appear in [effects.tsv](effects.tsv). [accounting.tsv](accounting.tsv) contains the decomposition. [omissions.tsv](omissions.tsv) gives the low-similarity omission sensitivity.

Use 4,096 paired draws. Independently resample molecular connectivity groups and receptor identities from the full receiving panel with replacement, then multiply row multiplicities. Each method receives the same weights. AUROC counts half for ties. Average precision includes whole tied blocks. Scale within-group counts to the original group size. For the globally ranked budget, reapply the original total call fraction to the resampled full panel and standardise the number of calls to 1,629. For fixed allocations instead reapply each group's own original fraction and standardise within that group. These treatments give different uncertainty for the same observed gain.

For example the low group's global gain of 75 reports has a nominal interval [5.24, 133.71] when the allocation can move. Conditioning on the two observed allocations narrows it to [61.59, 78.00]. Only the former reflects variation in which groups receive the calls. The full-panel nominal comparator remains the original global-budget analysis. The simultaneous sensitivity uses the 95th percentile of the largest absolute standardised centred difference across 90 direct and 36 accounting contrasts. This does not adjust for selecting the subgroup or models from the wider research programme. The scores and thresholds are fixed across draws.

The practical lead is to test a budget-aware ranker for receptors poorly covered by training history. Measure its impact on the better-covered group explicitly. Moving more calls to the difficult group alone would have lost reports overall under this decomposition.

## Reproduce

From this folder use Python 3.11 with standard libraries for the arithmetic checks. Pass the existing `graphs/paths/public` aggregate directory as `UPSTREAM`.

```sh
python -B check_distance22.py "$UPSTREAM"
```

For authorised replay use NumPy 1.26.4 with one numerical thread. `GRAPH` is the protected `degreePathA` root including locked scores and the original summaries. `STRATA` is the protected `family/matchedA/locked/choices.npz`. `CORE` contains the original `protein.npz`. `REVIEW` is exclusively the already-examined BioSNAP `unseen_protein` development directory. Choose a fresh destination. The immutable inputs are pinned in [receipt.json](receipt.json). `omissions22.py` checks the observed AUROC and workload counts independently before running its deletion sensitivity.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B receptor_distance22.py "$GRAPH" "$STRATA" "$CORE" "$REVIEW" "$NEW"
python -B omissions22.py "$GRAPH" "$STRATA" "$CORE" "$REVIEW" "$NEW"
```

The locked subgroup files and threshold counts come from the earlier study. This supplementary read was designed after its outcomes were known. It introduces no new prediction route.
