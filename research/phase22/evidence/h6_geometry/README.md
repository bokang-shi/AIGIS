# Molecular geometry and opposing target preferences

**Finding.** Preserving the relation between atom types and their 3D positions increased recovery of both signed choices from .556273 to .562018. All six held screens improved. This matched contrast is evidence that the model can exploit geometric information in these molecules. The best previously selected [AIGIS reversal specialist](../h6/README.md) remains stronger in absolute terms.

## Matched comparisons

Each ligand prefers one of two receptors on an observed screen. A reversal consists of two ligands with opposite measured preferences. Ordering asks which ligand is more favourable to the first receptor. Getting both choices right also requires each predicted margin to have the correct sign. There are 84,578 choices and 162,821 reversals, with extensive reuse of compounds and targets. These are separate estimates which retain the six original screen weights.

| End point | One conformation | Permuted positions | Difference and nominal 95% interval | Screens favouring real positions |
|---|---:|---:|---:|---:|
| Choice | .807597 | .806708 | +.000889 [−.000749, +.002527] | 5 of 6 |
| Reversal ordering | .833547 | .831652 | +.001894 [−.000534, +.004323] | 6 of 6 |
| Both choices correct | .562018 | .556273 | **+.005745 [+.000751, +.010739]** | 6 of 6 |

For the last contrast, omission of any one screen leaves gains of +.002889 or larger. The unblended vote gives +.005291 [.000561, .010020]. On the subset with geometry available, both-choice accuracy was .576005 against .569793. On GPCRs it fell from .522768 to .519433. These exploratory comparisons share data and carry no correction for selecting across views.

The model with the best choice result in this series used historical evidence and reached .808793. The prior AIGIS .810817, PPB3 .814402 and PPB4 .817919 remain higher. The best geometry reversal ordering was .837596, short of PPB3 .840202 and AIGIS .846179. All results refer to previously inspected development screens.

## Design

Two seeded ETKDGv3 free-ligand conformations were attempted per entry. Across 746,361 input positions on six axes, 742,020 yielded both, 14 yielded one and 4,327 yielded neither. Multiple axes can contain the same compound. On the choice axis, 1,326 of 1,329 supplied entries yielded both. Keep failed embeddings explicit. No protein-bound conformation was measured or inferred here.

For the matched control, preserve all pairwise distances from the first conformation, then permute which atom labels receive those coordinates. Build 12-bin distance profiles over 28 unordered heavy-atom type combinations. Compare against the historical chemical evidence using the same learned model, hold out a whole screen and exclude overlapping chemical groups. Also test graph distances, two-conformer summaries, moment features, a geometry residual after topology, protein transfer and controls for receptor alignment.

Each of 12 feature sets has 6 held screens × 3 objectives × 3 seeds, for 648 fits. Each fit contributes a half-length and final checkpoint with weights .35 and .65. Mix direct choice, preference change and switch margins with weights .28, .42 and .30. For the comparison in the table, average this mixture with the existing ordinary margin using equal weights. The two corresponding names are `positions_mix_hedge` and `shuffled_mix_hedge`. The evidence concerns ranking measured preferences. It does not establish a direct mechanism of binding.

See [overall results](summary.tsv), [paired comparisons](paired.tsv), [screen results](arms.tsv), [subgroups](groups.tsv), [model sizes](sizes.tsv), [seeds](seeds.tsv) and [input and output digests](receipt.json). The public tables retain missing standard errors where a kind of grouping does not apply. The model predictions remain in controlled storage.

## Historical response estimates

The [discriminant study](discriminants/README.md) tests whether chemical fingerprints benefit from a second, three-dimensional representation. It preserves the matched geometry control and reports the individual outcomes.
