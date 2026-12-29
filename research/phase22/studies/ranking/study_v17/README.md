# Calendar networks, static target assignment and peer information

This study evaluates 12 neural predictors on both retrieval and measured active–weak comparisons. All models are experimental. They use the existing architecture and the same 2,117 eligible receptors. Run `python verify.py` to check the full table and source signatures alongside the preceding study folders.

The primary evaluation is the original later development roster after the standing exclusion of query 15,874. It contains 18,323 eligible rows, 14,631 with a measured active and 6,119 with opposing labels, comprising 10,753 measured pairs. The historical fit uses only earlier assay years to predict each new identity’s first year. The chemistry census and conflict resolution are retrospective, and the protein information is contemporary. This is a development comparison with held forecast clocks.

## Main paired results

MAP@10 uses the combined full-catalogue retrieval head. The intervals below are 95% paired chemical-group bootstrap estimates based on 4,096 resamples. Net retrieval counts are computed at ten over all eligible queries. A negative weak count is favourable.

| First fit → second fit | First | Second | Change [95%] | Active | Weak |
|---|---:|---:|---:|---:|---:|
| Zero static channels → aligned calendar | .543801 | .557304 | +.013503 [−.003135, .030170] | +248 | +387 |
| Burden-matched static shuffle → aligned calendar | .540661 | .557304 | +.016643 [.000905, .033150] | +409 | +537 |
| Burden-matched static shuffle → aligned Joint | .569429 | .574901 | +.005472 [−.010899, .025304] | +269 | −2 |
| Matched private → Joint, through 2023 | .550939 | .574901 | +.023962 [.006958, .043704] | +337 | −143 |
| Matched private → Joint, through 2022 | .530214 | .555372 | +.025158 [.013029, .037845] | +342 | −774 |

The clearest effect comes from peer information and the 16 additional peer-supported candidate slots. Both changes operate together in the private versus Joint comparison. Among the 6,688 positive queries with similarity below .50, the earlier-clock contrast reaches +.03480 [.01788, .05172] using clustered t intervals, with +259 actives and −282 weak targets in the corresponding low-similarity subgroup. Removing groups 2, 7, 27 and 78 leaves +.02701 [.01452, .03950] over 14,083 positive queries. The rarest stratum, with at most five prior positive observations for its least-supported active, does not show a reliable improvement.

A matched static shuffle reassigns the full protein profile within 16 strata of assay support visible before the first training year. The profile contains 256 sequence dimensions, 192 Pfam, 192 InterPro and 80 prior molecular-function dimensions. Removing or shuffling this profile leaves target identity, earlier assay history and chemical evidence available. The larger calendar effects carry extra weak targets. The original matched tests use one seed per family. Additional domain-matched controls constitute a separate experiment.

## Measured pairs and fixed-list tests

The paired sign head improves from .739477 to .798321 on measured opposing interactions when adding peer information, although its grouped uncertainty spans zero. Pair scoring uses all measured interactions after freezing the full forecast. The list preference instead counts untied hits within ten and assigns half credit to a pair missed entirely. An additional sensitivity test freezes the first three positions and every member of an earlier signed roster, then reorders positions 4–10. The membership and all protected prefixes remain unchanged.

These stand-alone calendar models trail the established full predictor in absolute MAP. They support controlled tests of representation and peer effects. The fixed-list sensitivity is a separate analytical diagnostic and supplies no promotion decision.

## Table guide

- `networks.tsv` links training conditions, parameter counts, repeated profile digests, forecast signatures and model digests. Labels ending in held and the historical family stop at 2022.
- `retrieval.tsv` and `preference.tsv` report all eight retrieval heads and eight measured-pair scores per network. `earlier.tsv` contains additional 2023 summaries from the four earlier-clock networks.
- `matched.tsv` gives head-specific paired effects, clustered intervals, positive and negative movements and subgroup sensitivity. Resampling estimates appear for the main combined and sign heads. The four later libraries supply a coarse sensitivity check.
- `fixed_order.tsv` gives the separate late-ranking audit. `NA` means the result is unavailable for that row.
