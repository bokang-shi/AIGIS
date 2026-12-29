# First-rank recovery on 100 drugs

**R07629** is the clean 100-drug comparison with a local seven-network PPB3 refit. Its common training resource is the D core. All 1,270 query parent connectivities are absent. The 862,077 training structures have 1,639,867 historical associations with 8,336 ChEMBL targets. Equal eligible training records do not imply equal representations, network counts or computing cost.

The query panel has 100 drugs, 85 chemical-scaffold groups and 1,051 previously reviewed public associations. The reference includes nonhuman and nonprotein targets. The task is to retrieve records. A false positive can be an unmeasured association. The results do not establish binding affinity, pharmacological selectivity or human-proteome performance. No reserved outcome is part of this study.

## How to read the files

1. Start with `RESULTS.md`, then `combined/priority.tsv`. The overall table shows each distinct policy name once. Some policies return exactly the same first predictions. A numerically best row discovered on these 100 drugs is exploratory.
2. `geometry` contains 27 projected, control and mixture policies plus two fixed historical comparisons. `PROTOCOL.md` describes the original design. The Phase XVII base already included a local group-deletion kernel. The contrast concerns additional signed projections and a first-hit objective.
3. `duel` contains 14 responses and the two controls. `CONTEST.md` describes the pairwise comparison and the two fixed sets of ten. These models cannot change admissions.
4. `reporting` contains 24 responses and the two controls. `BREADTH.md` describes the candidate-set models and the change-of-prior assumptions. The 45 neural fits span three architectures, three seeds and four development folds plus a full model. The `breadth.tsv` scores evaluate the hidden class on development folds only. `coverage.tsv` shows how many positions from each historical set fell inside the 24 neural offers.
5. Each family’s `selection.tsv` gives the training decision, `development.tsv` the full and breadth-specific training checks, `metrics.tsv` the application points, and `paired.tsv` the application differences. `primary` marks a prespecified comparison, and `development_selected` is a separate flag. An unaltered historical control can win the selection step.
6. `combined/ceilings.tsv` separates nomination, admission and ordering opportunities. `combined/strata.tsv` shows exploratory performance by reported profile size and highest mean Dice similarity to any eligible training ligand. These post-outcome strata are unavailable to the decision method. `READOUT.md` defines them and the joint bootstrap sensitivity.

## Metrics and uncertainty

All scored lists contain ten unique targets. Hit@1 and Hit@10 are the fractions of drugs with at least one correct prediction in the respective lists. The `first` column counts successful top positions. `records` counts correct associations across all drugs. Precision divides that count by 1,000. Recall and reciprocal rank are averaged per query. Average precision sums precision at each matched position and divides by all true records for that drug, including those beyond the ten-output budget. This historical denominator differs from some fixed-budget AIGIS tables.

All application intervals in the main comparisons use the same 6,000 paired scaffold draws as the earlier analysis. The exact sign statistic on discordant individual drugs ignores scaffold dependence and serves only as a secondary reading. For the training panels, the difference columns use the Phase XVII reference, group-centred influence contributions and a normal interval. These diagnostics condition on fitted models. The older scoring hierarchy reuses development roles. The pure neural free-list policies use the original fixed-reference nomination order before the held-series rank models. Other projections and protected mixtures retain the historical scoring path.

The packet is aggregate only. Its `c2.json` manifest lists each canonical file and SHA-256 digest. Experimental weights, row-level forecasts and runtime artefacts reside in the separate private archive.
