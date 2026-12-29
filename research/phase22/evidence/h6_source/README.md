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
