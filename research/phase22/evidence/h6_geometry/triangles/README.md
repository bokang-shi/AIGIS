# Testing two-conformer pharmacophore geometry

Ligands with opposite measured preferences form a reversal. The primary question was whether preserving the correct assignment of pharmacophore types to a triangle of three points improves the decisions. Use the same two free conformations on either side of this comparison. Shuffle the site types within each molecule for the control. A free conformation does not establish a binding pose. The 396-receptor historical axis and 1,329 query addresses are fixed.

| Matched primary comparison | Aligned | Reassigned | Change and nominal 95% interval | Screens ahead |
|---|---:|---:|---:|---:|
| Choose the active target | .804861 | .801132 | +.003729 [−.000858, +.008316] | 5/6 |
| Order opposite preferences | .832130 | .829802 | +.002329 [−.000494, +.005151] | 3/6 |
| Both signs correct | .560219 | .555625 | +.004594 [−.002651, +.011839] | 4/6 |

The specified light addition to the ordinary score was directionally better on each measure. Its intervals include zero. This weakens a general claim of geometric benefit even though a previous [distance-based study](../README.md) had a positive interval for both signs.

## Where recovery improved

The exploratory triangle-based direct vote combined with the exposure correction got both signs right on **.583424** of reversals, up from the earlier .581015 development maximum. It exceeded the ordinary .559227 by .024198 [.013024, .035371], PPB3 by .068122 [.046533, .089711] and PPB4 by .077967 [.057157, .098777]. For this blend, choice was .803053 and reversal ordering was .837591. The matched reassignment scored .577080 on both signs. The intervals above compare the selected complete blend with other methods. They do not isolate the effect of geometry.

The primary comparison counts 84,578 choices and 162,821 reversals, with original weighting over six screens and repeated structures. Tables include all 250 geometry policies plus seven references. The interval uses the largest cluster standard error among applicable identity, scaffold and target-pair groupings. It conditions on the predictions and omits selection and refit uncertainty. Opponent training histories differ. No competitor score was provided to the new estimator.

[Study design](../../../studies/shape/TRIANGLES.md) · [Run record](../../../studies/shape/triangles.json) · [Summary](summary.tsv) · [By screen](arms.tsv) · [Paired differences](paired.tsv) · [Input signatures](receipt.json)
