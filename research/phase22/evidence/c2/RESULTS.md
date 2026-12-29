# C2 · First predictions for 100 approved drugs

**The prespecified reporting-breadth model put a known target first for 53 of 100 drugs. The seven-network PPB3 refit did so for 51.** AIGIS alone succeeded on four drugs, PPB3 alone on two, both on 49 and neither on 45. The paired 95% scaffold interval for the difference is −2.83 to +6.73 percentage points. This is a numerical lead on a previously studied panel. It is too small to establish a reliable improvement.

Two other results belong alongside 53. Selection based on grouped D training data led to policies with **49** first hits. The largest counts found after examining the full menu were **54**. These answer different questions.

## Matched development results

All rows use the original D training resource with the query parents excluded. The mixed target catalogue contains 8,336 ChEMBL entities. The 100 drugs have 1,051 reported associations. Each list contains ten targets. Counts at one and ten give the number of drugs with a successful return. Records count all recovered drug–target associations.

| Policy | First | In ten | Records | Recall@10 | MAP@10 | Mean reciprocal rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPB3 refit | 51 | 82 | 234 | .472547 | .318488 | .606286 |
| Phase XVII | 49 | 82 | 244 | .488443 | .330138 | .600607 |
| Phase XX | 51 | 81 | 245 | .491766 | .333845 | .607147 |
| Geometry primary | 47 | 82 | 244 | .488443 | .324924 | .589409 |
| Pairwise primary | 50 | 82 | 244 | .488443 | .331887 | .603742 |
| Breadth primary | 53 | 82 | 244 | .488443 | .333612 | .618937 |
| Equal breadth prior, original ten | 54 | 82 | 244 | .488443 | .332987 | .620496 |
| Equal breadth prior, Phase XX ten | 54 | 81 | 245 | .491766 | .333301 | .618492 |
| Broad head plus original scores | 54 | 82 | 244 | .488443 | .333699 | .619619 |

The breadth primary (`breadth_mild_order`) reorders the Phase XVII ten, so it cannot change which associations appear. Thirteen first choices changed, four from misses to hits and none from hits to misses. Compared with Phase XX it gains two first hits and one additional drug at ten but loses one association and .000232 MAP. Compared with PPB3 it gains ten associations [−4.21, +24.58] and .015124 MAP [−.012818, +.041484]. A separate exploratory blend of the point model and original scores reaches .337233 MAP with 50 first hits.

## Why estimate reporting breadth?

Reported associations are unevenly distributed. Only 692 of 13,824 D development compounds (5.0%) have at least five reports. In the 100-drug application, 42 drugs have that many and together account for 942 of 1,051 records. This latter count is a post-prediction observation. The network receives no query report counts. It estimates the probabilities of one, two to four, and at least five reports from chemical evidence on the first 24 nominees. It then combines conditional candidate scores. The primary assumption divides each predicted class weight by the square root of its training frequency before renormalising.

With the Phase XVII set of ten, the individual candidate network gives 49 first hits, the interacting network 51, the unmodified breadth mixture 51 and the primary mixture 53. The last step adds two first hits and loses none. Its paired MAP increment against the unmodified mixture is +.001486 [.000182, .002812]. The broad class itself is predictable within D development, with grouped out-of-fold AUROC .882693 and AP .450425. That does not show that any assumed prior matches the 100 drugs.

The neural shortlist contains 936 of the 1,000 original slots and all 100 original leaders. Missing members retain their original positions. Selecting an unrestricted ten from the 24 with the same mild-shift score retrieves 241 associations and gives 52 first hits. Protecting the historical admission set was useful.

## Check the development decision and sensitivity

On the D development folds the breadth primary lost 125 first hits to Phase XVII, including 13 among profiles with at least five records. It lost .007587 MAP as well. The geometry and reporting selectors both retained Phase XVII. The pairwise selector chose `historical_promote_order`, with the same aggregate 100-drug performance. The all-development selector therefore did not recover the apparent first-hit gain.

The primary achieved 8/30, 13/28 and 32/42 first hits in the three report-count strata, against 8, 12 and 31 for PPB3. Both methods recovered 2/9 among drugs below .70 maximum mean Dice to eligible training chemistry. All net extra first hits came from the other 91 drugs. The data give little information about chemically distant drugs.

All three families were locked before the common outcome read. The application contains 85 scaffold groups. The paired intervals use 6,000 joint resamples. Only six individual drugs have discordant first-hit outcomes for the primary versus PPB3 (two-sided sign test .6875). The simultaneous sensitivity band for that difference across the 67 locked AIGIS policies is −7.30 to +11.30 points. There are 33 distinct first-choice vectors. The equal-prior post hoc best has a nominal interval of −2.04 to +8.16 points. Neither interval accounts for earlier benchmark use or fresh fitting.

## Where more reports could be recovered

The full ten-slot budget allows at most 456 true records given the known profile sizes. The reference covers 1,040 of 1,051 records and allows at most 451 in the ten. The 64 nominees contain 508, with at least one for 93 drugs and room to recover 354 at ten. Restricting nomination to the first 24 leaves 361 records and a 306-record ceiling across 86 reachable drugs. The Phase XVII ten contain at least one report for 82 drugs. With hindsight the best possible ordering of those fixed sets could therefore yield 82 first hits. Better ordering cannot recover an absent target.

Use the reporting-shift mechanism as a candidate for a fresh test on a population chosen in advance. Keep the pre-existing historical predictors for routine use. The evidence does not justify retuning the prior on the same 100 drugs. See [the complete comparison](combined/priority.tsv), [operating contrasts](reporting/paired.tsv), [coverage](reporting/coverage.tsv), [training selection](reporting/selection.tsv), [ceilings](combined/ceilings.tsv) and [strata](combined/strata.tsv).
