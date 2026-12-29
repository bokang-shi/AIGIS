# Retrieval and pharmacological discrimination diverge

This retrospective analysis uses historical AIGIS D on the 573 marketed compounds and 2,607 targets in [the approved-drug intersection](ATLAS_PROTOCOL.md). It evaluates public releases on common rows. Only the PPB3 refit has a comparable training control. AIGIS D combines sparse retrieval and a lower-scoring dense fallback. Its score is designed for ranking proteins within a query, so cross-drug results measure its suitability for another purpose.

The [Atlas release](https://doi.org/10.5281/zenodo.8406762) has many per-endpoint estimates. [The authors' account](https://nur.nu.edu.kz/items/2b35873e-4632-432a-9fe1-807a693220b6/full) describes using BindingDB for training. A common public study could have contributed to both prediction training and the ChEMBL comparison. Exact pair-level overlap was unavailable. Do not interpret either method's performance as new-chemical, independent or exposure-matched evidence.

## Where the release leads

Each eligible drug has both measured strong and weak examples after discordance exclusion. Each drug counts once. Scores are within-drug AUROC. Intervals are conditional approximate paired 95% intervals grouped by scaffold. Multiple endpoint panels may include the same drug.

| Panel | Drugs | AIGIS D | Atlas | AIGIS D minus Atlas |
|---|---:|---:|---:|---:|
| Mixed versus mean pIC50 | 168 | 0.76894 | 0.83580 | −0.06686 [−0.11296, −0.02075] |
| IC50 versus mean pIC50 | 110 | 0.75313 | 0.87772 | −0.12459 [−0.19389, −0.05529] |
| Kd versus mean pKd | 35 | 0.69140 | 0.82266 | −0.13126 [−0.22339, −0.03912] |
| Ki versus mean pKi | 44 | 0.78549 | 0.87546 | −0.08997 [−0.19516, +0.01521] |

A target's mean pIC50 over non-panel Atlas drugs gives 0.67785 without any query identity. Subtracting this mean from each forecast reduces Atlas AUROC from 0.83580 to 0.79182. The remaining 0.02288 lead has an interval spanning zero. On the 110 IC50 panels it still reaches 0.8461 after centering. Target baselines explain part of the lead. There is also evidence of compound-specific discrimination. AIGIS still leads on finding the target in the first place, with MAP@10 0.36789 on the 444 positive queries against the Atlas primary pKd score of 0.00911, CASTER-DTA 0.01519 and PPB3 refit 0.32469. The denominator includes all recorded positives.

## Can the methods reverse the ranking between two drugs?

For 46 drugs and 254 proteins, we found 47,595 comparisons in which each drug has the opposite measured preference over the same two proteins. The contrast subtracts one drug's score difference from the other's. Any additive effect of drug or protein alone gives exactly zero, counted as half credit. All eligible drug pairs crossed scaffold groups. Weighting each of 480 distinct drug pairs equally gives the following mean accuracy.

| AIGIS D | PPB3 refit | CASTER-DTA | Atlas pIC50 | Atlas pKd | Atlas equal rank |
|---:|---:|---:|---:|---:|---:|
| 0.7486 | 0.7550 | 0.7996 | 0.7278 | **0.9085** | 0.8647 |

The 40,664 comparisons sharing at least one endpoint retain 0.9141 for Atlas pKd. These rectangles overlap extensively and their count must never serve as the number of independent observations. Nonlinear transformations of scores can change this difference-of-differences statistic.

**Development priority.** Learn endpoint-conditioned differences on training panels with study and scaffold exclusion. Explicitly test reversal preferences and absolute cross-drug calibration. Keep the broad retrieval stage separate so that conditional scores cannot displace supported nominations without a demonstrated benefit. Do not import the published answers as training features.

## Evidence

GPUs were unused. The CX3 evaluation release was `ab664f015ba603a7`, job 333194. It read the signed parent `4613f86177dfc6c9` with the predeclared [diagnostic protocol](ATLAS_DISCRIMINATION.md). Local assembly used the existing public comparison table and anonymous aggregate success counts. The paired summary manifest SHA-256 is `ed1c9d4004990902751cc8c87e964039806cee46611104db5b71f35744c62db7`. The complete tables are `modern/atlas/endpoints/paired/{diagnosis,interaction,paired}.tsv` under the private XIX runtime root.
