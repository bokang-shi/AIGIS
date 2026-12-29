# Where the PPB comparison changes direction

The six-screen comparison includes both previously reported drug–target associations and those absent from an older public evidence bank. We joined the locked scores to an independent, local reconstruction of ChEMBL 34 positives. The **ordinary historical AIGIS predictor** is the primary analysis here. It requires no selection from the new ranking grid.

## Results

The first line retains the [historical weighting rule](../h6/README.md). The next lines give one vote per observed choice or reversal within the stated subset. The same forecast, assay sign and eligible target pair are used for each method.

| Comparison | Records | Ordinary AIGIS | PPB3 mean | PPB4 maximum |
|---|---:|---:|---:|---:|
| All choices, original weighting | 84,578 | .808551 | .814402 | **.817919** |
| All choices, pooled | 84,578 | **.775379** | .770496 | .774078 |
| Only the active association is listed | 36,174 | .932908 | **.995245** | .987367 |
| Neither association is listed | 35,059 | **.632134** | .585213 | .599532 |
| No association with any mapped human target is listed for the compound | 19,890 | **.681046** | .610860 | .618250 |
| Neither association listed for either ligand, reversal order | 8,713 | **.644898** | .607254 | .595088 |
| Same reversals, both choices correct | 8,713 | **.302192** | .220131 | .233215 |

When neither association was listed, the pooled AIGIS advantage was +.046921 against PPB3 [.021129, .072712] and +.032602 against PPB4 [.003892, .061313]. The 35,059 choices represent 490 chemical identities, 306 transitive chemical groups and 496 panels. The 8,713 reversals represent 383 identities and 257 groups. Observations within a molecule are not independent. The most restrictive compound-level subset contains 169 identities. There, the pooled choice gains were +.070186 [.053171, .087201] and +.062795 [.029403, .096188], respectively.

**The full choice deficit is concentrated in one category.** Under the original weights the 36,174 choices with only an active association listed account for −.035621 against PPB3 and −.031835 against PPB4. Each of the other three disjoint categories contributes positively. Their sum narrows the overall deficits to −.005851 and −.009367. This accounting is exact on the original scale. It does not estimate a causal effect of training exposure.

## Weighting and support

The T arm contributes 30,287 of the 35,059 choices with neither association listed. The other five arms contribute 8, 2,628, 2,063, 49 and 24. Reweighting the tiny remaining arms as whole studies can exaggerate differences. The minimum pooled advantage across single-screen deletions is +.034577 over PPB3 and +.030337 over PPB4. Retaining the original mass of each qualifying choice and renormalising once yields .755056, .714067 and .731404. In that analysis the difference from PPB4 spans zero. Restricting to the three screens with at least ten remaining panels gives .763651, .724562 and .743325 under screen balancing. Both intervals span zero under that restriction.

Among the S screens, 1,143 of 1,144 and 344 of 348 distinct measured active associations in the choice set also occur in the reconstruction, respectively. Only 49 and 24 choices remain after excluding either listed association. In particular, the S screen with 116,277 opposite-preference comparisons contributes zero reversals where both ligands are free of those prior reports. The comparison of that subset is an evaluation on a different population.

## Scope and reproducibility

Match each compound's submitted or parent connectivity key and the exact human target identifier in the same 2,637-protein address space. Join only after the predictions are frozen. A hit is a previously listed positive association in a reconstruction. Neither official PPB training membership nor exposure of a specific model to any assay is known. A missing join is not evidence of novelty across all databases. Some previously listed positives are weak on a particular screen. The `only_active` group depends on the later measured sign and is only a diagnostic. No such grouping enters inference.

The [analysis code](../../studies/choice/prior22.py) pins all five resources in [the receipt](receipt.json). Run it with the private B/C/P23 six-screen packet, matched identity sidecar, target registry, reconstructed positives and signed nested predictions. The script requires five explicit paths and an output directory. Existing forecasts remain read-only. Primary inputs are the ordinary and two released comparator scores. The extra policies are sensitivity analyses. [Coverage](coverage.tsv) uses screen 0 for the full set. The [additive decomposition](parts.tsv), [per-screen estimates](screens.tsv), [reweighted scores](scores.tsv), [paired gaps](paired.tsv) and [weighting sensitivities](sensitivity.tsv) contain all strata.

Intervals are nominal paired normal intervals conditional on the fixed predictions and sampled screens. For pooled and fixed-mass differences, cluster the centred weighted differences by identity, chemical group or target pair and report the largest of the three standard errors. For reversals, associate each influence with both ligands. The equal-screen sensitivities centre within screen. These dependence diagnostics omit model selection, refitting and future-screen variability. The original two choice rows in the competitive register stay with PPB3 and PPB4.
