# Measured pharmacology on the common approved panel

**Two different questions lead to different winners.** Ranking receptors for one compound reached .865856 mixed AUROC over 168 drugs. Ranking compounds for one receptor reached .802522 over 351 targets. Each improves the corresponding Phase XX specialist. A three-channel transformation of DTA Atlas remains stronger on the second task. Both new scores are development selections on different output heads.

## Comparisons

| Question | Units | Earlier AIGIS | Selected AIGIS | Best raw Atlas | Best Atlas including transformations |
|---|---:|---:|---:|---:|---:|
| Targets per drug · mixed | 168 | .848434 | **.865856** | .835795 | .835795 |
| Targets per drug · Kd | 35 | .818493 | **.831682** | .822659 | .825616 |
| Targets per drug · Ki | 44 | .867582 | **.913352** | .875461 | .875461 |
| Targets per drug · IC50 | 110 | .850440 | .873526 | .877724 | **.877724** |
| Targets per drug · Kd within a paper | 29 | .748111 | .763679 | .799076 | **.834193** |
| Drugs per receptor · mixed | 351 | .736888 | .802522 | .778019 | **.835847** |
| Drugs per receptor · different scaffolds | 350 | .734126 | .800140 | .779973 | **.835329** |
| Drugs per receptor · Kd | 231 | .714438 | .810470 | .881058 | **.881058** |
| Drugs per receptor · Ki | 42 | .881574 | .910304 | .946380 | **.946380** |
| Drugs per receptor · IC50 | 93 | .790511 | .813999 | .874114 | **.874114** |
| Opposite preferences · agreement | 480 drug pairs | .821120 | .843844 | .908486 | **.909511** |

[All panels, denominators and winners](comparison.tsv) · [Reversal comparisons](selectivity_comparison.tsv) · [Sensitivity choices](sensitivity.tsv)

Each AUROC is an equally weighted mean over eligible drugs or receptors with a measured active and a measured weak observation. Rows can share both measurements and compounds. A single assay may contribute to several summaries. AUROC is the probability of ordering an active above a weak observation, counting a tie as half. The mixed rows include 161,779 within-drug and 13,734 within-receptor comparisons. The last row uses correct ordering of differences, averaged within and then over drug pairs, across 47,595 reversals on 46 drugs and 254 receptors. It is a separate metric.

The benchmark includes 573 approved compounds and 2,607 common receptors before measurement filtering. The D bank excludes the approved identities and comparison documents under the historical filter. Model development uses 639,648 qualifying quantitative reports and an auxiliary concentration experiment on 135 historical molecules and 215 kinases. Those two concentrations estimate relative inhibition. They do not supply measured Kd. The external models have different training sources with unknown overlap. We never feed their scores into AIGIS. The three raw alternatives are the released IC50, Kd and Ki outputs. Additional transforms are our analyses of those outputs. The mixed within-receptor comparison originally used the IC50 readout (.716877). Raw Kd (.778019) and the equally weighted average of three within-drug receptor ranks (.835847) are stronger references.

## What carried over to a fresh panel of initialisations?

The [molecular kernel model](../../studies/response/LANDMARK.md) transferred historical concentration and inhibition observations to every approved structure. A Ki ordering margin, mixed at 30% with the Phase XX choice predictor, reached .865856 on the mixed panel. Its advantage was +.017421 [−.003467, +.038310] over that earlier predictor and +.030060 [−.012724, +.072845] over the strongest raw Atlas head. Its IC50 gap to Atlas narrowed to .004197. The [next five seeds](../../studies/response/ORDERED.md) excluded the exploratory seed. Their ensemble did not reproduce these gains.

| Same margin and mixing weight | Mixed | IC50 |
|---|---:|---:|
| Phase XX choice, same reference | .848434 | .843647 |
| First high-weight fit | .865856 | .873526 |
| Five further fits per arm | .841452 | .837691 |
| Lower weight on preference reversals | .832838 | .828549 |
| Remove biological features | .834286 | .826332 |
| Reassign biological features | .828975 | .822842 |
| No percentage losses | .849508 | .836052 |
| Shuffle reported fractions | .830520 | .829821 |

The aligned biological features and high emphasis on preference reversals merit another test under this fixed readout. The percentage losses alone cannot explain the observed gain. Removing them improves the repeated mixed score. The mixed compound-ranking leader gained +.065634 [+.043679, +.087590] over the earlier paired estimator under receptor grouping. Raw Kd trails by .024503 but the rank transformation leads by .033325. The assay-specific and reversal deficits remain substantial.

## What earlier controlled comparisons explain

The intervals below refer to fixed earlier policies with their own [group deletion analysis](grouped/contrasts.tsv). Keep these separate from the later selected scores above.

- **Target ranking.** A four-seed ordinal response distribution without an extra protein representation raised the mixed score from .848434 to .861396. [All four individual runs](ordinal.tsv) exceeded .835795. A gated correction using relative inhibition reached .863038. Its improvement over .848434 was +.014603, with a scaffold-grouped 95% interval of [−.006129, +.035336]. Versus raw Atlas IC50 it was +.027242 [−.016940, +.071425]. Restricting Kd comparisons to one paper changes the direction of the comparison.
- **Compound ranking.** A predicted average inhibition signal applied to receptors near an anchor kinase increased the mixed result to .801413. The gain over the historical paired model is +.064525 [+.042818, +.086231] when receptors are the groups. The change versus raw Kd is +.023394 [−.013711, +.060498], and versus the three-rank transform it is −.034434 [−.065146, −.003723]. The [receiving panels](grouped/anchors.tsv) include 136 anchor and 215 other eligible receptors.
- **Dependence.** Many receptors share the same drugs. Deleting one scaffold and rebuilding eligibility gives a much wider jackknife interval [−.060099, +.189148] for the +.064525 gain. The smallest change after excluding any one molecule is +.005709. The Kd screening comparison has 39 contributing compounds. Replication requires independent chemical series.
- **Biological attribution.** A decoy representation gave .801175 on within-receptor screening. The difference of +.000237 [−.000279, +.000754] is small. Molecular response propensity explains most of this result. Reassigning anchor columns alone cannot change the intercept-only correction. Matched dose permutations and relative corrections are more informative than that particular control.
- **Opposite preferences.** The improvement of +.022723 has a scaffold deletion interval of [+.003570, +.041876] and remains at least +.015947 after dropping a single drug. The raw Kd comparator leads by .064642. This challenge cancels additive compound and receptor effects, making it an especially useful check on selectivity.

The intervals are descriptive. They exclude the repeated search over heads, readouts and development policies. A nominally positive interval from one grouping need not survive another dependence model. There is no contribution to a locked evaluation or the production retrieval score.

## Reproduction

Run `python research/phase22/manuscript/response22.py` from the repository root to verify the [aggregate receipt](verified.json) and rebuild the comparisons in memory. With the authorised private results, pass `--export RESPONSE_ROOT ATLAS_ENDPOINTS --out NEW_DIRECTORY` to verify every input receipt and regenerate the full published bundle. See [training](../../studies/response/README.md), [profile transfer](../../studies/response/TRANSFER.md), [grouped comparisons](grouped/contrasts.tsv), [influence estimates](grouped/influence.tsv) [signed source references](../../studies/response/transfer.json) and [additional recipes](../../studies/response/extended.json).

The archive preserves 6,531 named records, including historical comparators, controls, variants and repeated implementations. These are not independent experiments. The main comparison excludes external models, declared negative controls, individual seed sensitivities and explicit cohort-ranking transforms. Some heads standardise globally with the complete unlabelled forecast bank. They are retrospective development variants. The best row for one endpoint can use a head named after a different training endpoint. There is no assumption that such a score is a calibrated affinity. The source tables retain all [111,027 panel values](responses.tsv), [19,593 reversal values](selectivity.tsv), [paired estimates for leaders](paired.tsv), [reversal sensitivity](reversal.tsv) and [Atlas controls](atlas.tsv).
