# Can competing kinase systems use the same unlabelled library?

AIGIS led on the equal-study average when every method had the same access to its peers. **PPB3 extended its lead on PKIS1.** These are research extensions of archived scores on the [same six development panels](../README.md). PPB3 and PPB4 did not ship these library operators. Training and historical association exposure differ between methods.

## One library per study

The 947 development rows form six libraries. For MAP@10, 744 rows with a measured positive contribute. Each of the six studies receives equal weight. The AIGIS columns use the historical dynamic specialist and the specialist with 15% of the new composite.

| Rule | PPB3 mean | PPB4 max | AIGIS dynamic | AIGIS 15% blend |
|---|---:|---:|---:|---:|
| Independent Prediction | .235644 | .186347 | **.293945** | .292457 |
| Neighbour average | .243007 | .199957 | .284015 | .289177 |
| Rank voting | .235612 | .185939 | .286816 | .289445 |
| Similarity-weighted voting | .236592 | .187871 | .289352 | .290409 |
| Confidence-weighted shift | .250768 | .206553 | .289640 | .292449 |
| Agreement and support transfer | .240829 | .196465 | .284975 | .290551 |

With the last rule, the blend's advantage over PPB3 was +.049723 [+.026954, +.072004] and over PPB4 was +.094087 [+.072819, +.115619]. Hit@1 was .657595 versus .520815 and .464367. Recall@10 was .386174 versus .320256 and .268856. The blend's own MAP@10 fell by .001906 [−.005721, +.001860] from Independent Prediction. The inter-system lead comes largely from the individual predictor.

On PKIS1, the same transfer rule raised PPB3 from .599805 to .624966, a change of +.025162 [+.001965, +.053788] across 123 positive rows. The blend fell from .395690 to .391717. On PKIS2 the blend reached .268936, ahead of .207626 and .209048. Across PKIS2, HMS and Kirhub with equal weight, the dynamic specialist reached .259188 versus .225463 and .215453. This latter subset is an exploratory sensitivity to historically exposed panels.

## Library construction and stress tests

Each operator reads the same 364 shared target positions from issued predictions. Earlier training exclusions still apply to every member. Up to 12 other distinct parent connectivities vote per recipient. Similarity combines chiral circular, feature circular and topological fingerprints with weights .56, .24 and .20. The transfer rule uses overlap of the two rank profiles to weight peers and a separate gate based on their chemical similarity. It combines their standardised scores, rank votes and support among their first twelve predictions. Grading subsequently restricts to measured positions and integrates over ties exactly.

Ten layouts include random batches of up to 8, 32 or 64, chemical series of up to 32, other scaffolds, dissimilar or random peers, and two mixed-study layouts. Mixtures stay within one training omission. The blend with transfer achieved .287802 in batches of eight and .292534 in batches of 32. The confidence-weighted shift on groups of up to 32 chemical neighbours led the blend's exploration at .294207, with PPB3 at .253525 and PPB4 at .208984. PPB4 reached its own maximum of .214833 in a mixed library. Treat the complete search as exploratory.

Every [issued digest](issued.json) was recorded before grading. The six base systems and nine operators across ten layouts produced 546 forecasts. The [library census](libraries.tsv), [scores](scores.tsv) and [paired effects](paired.tsv) retain all settings and the selected comparisons. Intervals use 4,096 paired resamples of 507 chemistry groups across all six studies, including 431 with positive rows. They condition on fitted models, fixed library memberships and peer scores, without selection correction. This study does not change the original deficit register or the software defaults.
