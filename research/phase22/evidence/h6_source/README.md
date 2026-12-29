# Matched-source classification control

The [six-screen protocol](../h6/README.md) fixes 84,578 single choices and 162,821 opposite-preference comparisons. The first question asks which receptor should be active for one ligand. The other two ask whether a model ranks the preference contrast correctly and whether it gets both signs right.

| Method | Choice | Opposite order | Both signs |
|---|---:|---:|---:|
| Released PPB3 mean | .814402 | .840202 | .515302 |
| Released PPB4 maximum | .817919 | .823141 | .505457 |
| Historical AIGIS ordinary | .808551 | .831946 | .559227 |
| PPB3-style positive classifier, first seed | .712570 | .755630 | .432894 |
| Same recipe, second seed | .736542 | .777928 | .471096 |
| Averaged margins | .742284 | .789570 | .473340 |
| Ordinary plus 5% of the two-seed relative margin | .810571 | .834284 | .550654 |

The positive-only control uses 620,607 eligible historical molecules from the B/C/P23 evidence and a 4,096-bit radius-two Morgan fingerprint. It uses the previously specified two hidden widths, dropout and optimiser. It tests a recipe under the AIGIS input restriction. It cannot reconstruct the released competitor's training data. The first seed trails ordinary by .095981 [−.117554, −.074409]. The strongest exploratory relative mixture leaves both published choice gaps open and falls just below the earlier .810817. Other candidates are in the [summary](check4B/summary.tsv). See [matched contrasts](check4B/paired.tsv), [per-screen outcomes](check4B/arms.tsv), [earlier exposure sensitivity](../h6_prior/README.md), [source](../../studies/choice/) and [fit arguments](../../studies/choice/transfer.json).

## Six latent representations and a paired historical control

A second study uses the final two-layer representations from six fits of the authorised B/C/P23 source. It estimates receptor-specific local density, global contrasts and conditional deviations. Each forecast normalises across 396 eligible receptors, independent of which other assays were measured. A different study requires that a historical molecule has measurements at **both** candidate receptors in the same endpoint category. It uses 63,118 eligible historical molecules, 2,644,833 such pairs and 334,952 discordances. Two observations for one molecule need not come from the same publication.

| Method | Choice | Reversal order | Both signs |
|---|---:|---:|---:|
| Historical ordinary | .808551 | .831946 | .559227 |
| Exposure-adjusted comparator | .807803 | .836855 | .572038 |
| Positive classifiers, prespecified correction | .805884 | .832099 | .557599 |
| Six classifiers, prespecified correction | .806682 | .832646 | .560263 |
| Historical co-measurement, primary correction | .808997 | .832860 | .553865 |
| Six-classifier logit average with exposure, exploratory | .805524 | .839871 | **.581015** |

The [six-model correction](lVoteA/paired.tsv) named `pre__logit__exposure` increased both-sign success over ordinary by .021788 [.010957, .032619] with a positive difference in all six arms. Against the exposure model alone the increment was .008976 [−.000186, .018139]. The margins over PPB3 and PPB4 were .065712 [.044097, .087327] and .075557 [.054520, .096595]. Each comparison improved in four arms and remained positive when any one arm was removed. The 162,821 reversal comparisons share molecules and target pairs. The intervals use the largest of the identity, scaffold and pair standard errors and do not adjust for selection.

The best single-choice result among the [two-classifier alternatives](lPosA/summary.tsv) was .810470. The [paired history](oPairA/summary.tsv) reached .809675. Of the 84,578 choices, [37,041 have no same-endpoint historical discordance](oPairA/bins.tsv) and account for 62.9% of the original weighting. Even where both directions have support, historical sign transfer was unhelpful on average. The pooled primary rule scored .670962 versus .676219 for ordinary there. Neither new approach closes the single-choice deficit against .814402 and .817919.

See [all six-model summaries](lVoteA/summary.tsv), [per-arm scores](lVoteA/arms.tsv), the [paired-history control](oPairA/paired.tsv) and the [recipe hashes](../../studies/choice/followup.json). Counts of alternative scores include repeated or coincident combinations, and every analysis uses the same development outcomes.

## Limiting deterioration on difficult donor screens

A [cross-screen fit](../../studies/choice/REGRET.md) trained a signed correction separately for each omitted screen. It excluded overlapping identities and scaffolds. The primary policy penalised donor screens where the correction made preference loss worse. On the six receiving screens it attained .792683 choice accuracy, down .015868 [−.023339, −.008398] against the ordinary predictor. Only one screen improved. Even the most favourable of the 88 corrections, including conservative variants, reached .808264 versus .808551 for the ordinary predictor.

The highest reversal-order accuracy here was .841643 and the highest recovery of both preferences was .577540. Earlier experiments already reached .846179 and .581015 on these respective measures. None merits switching the single-choice or reversal policy. The current evidence supports retaining the separate sign-recovery specialist and seeking evidence that resolves single choices without calibrating on the receiving screen.

[Scores](regret/summary.tsv) · [Omitted screens](regret/arms.tsv) · [Effects](regret/paired.tsv) · [Fit diagnostics](regret/optimisation.tsv) · [Run specifications](../../studies/choice/regret.json)
