# Kinase transfer, selectivity and historical exposure

**Question.** When information about a measured active association is scarce, can the same ten predictions recover more actives? The six published development panels include 947 molecules. Four study omissions keep a study and its linked chemistry out of the corresponding fitting set. The common panel scores only finite measurements among 364 shared targets. Each method submits 424 scores before application of that common mask. A positive requires more than 65% inhibition. The two other evaluation panels remain closed.

The [score table](scores.tsv) reports AP at ten divided by the number of positives for that query, averaged over positive queries. Tied ranks have their exact random-order expectation. The mean over six studies gives each study equal weight. The count analysis below gives each measured active association equal weight, regardless of how many other actives a query has. The two metrics need not select the same model.

## Original comparisons

| Model | PKIS1 MAP@10 | PKIS1 Hit@1 | PKIS1 Recall@10 | PKIS1 AUROC | Six-study MAP@10 |
|---|---:|---:|---:|---:|---:|
| PPB3 mean | **.599805** | **.593496** | **.849778** | **.971495** | .235644 |
| PPB4 maximum | .413560 | .487805 | .628265 | .870956 | .186347 |
| Earlier AIGIS receptor specialist | .391145 | .544715 | .567122 | .873553 | .290186 |
| AIGIS with 15% new composite | .395690 | .544715 | .571005 | .875201 | .292457 |
| Historical dynamic expert | .366470 | .520325 | .529118 | .855683 | **.293945** |

The selected 15% addition to the standardised receptor specialist combines the two score fields before masking. In [4,096 paired group resamples](paired.tsv), the change in PKIS1 MAP@10 versus the receptor specialist is +.004545 [−.001341, +.011540]. The losses against PPB3 and PPB4 are −.204115 [−.300788, −.100998] and −.017870 [−.080502, +.051138]. The original deficits stay open. Additional [3D historical response specialists](recovery/scores.tsv) reached .394447. The leading new [neural memory blend](memory/scores.tsv) reached .390783. These are development selections.

Retaining aligned protein relationships in the separately fitted composite improved PKIS1 MAP@10 from .315576 to .356143 relative to reassignment. The paired difference is +.040567 [+.009187, +.094716]. The corresponding six-study difference is +.006392 [−.000603, +.016115]. This isolates the transfer graph in a model that retains other information. It cannot estimate the full contribution of protein biology.

## Historical exposure with fixed original lists

The [initial overlap audit](exposure/exposure.tsv) joins the first 14 characters of the InChIKey of the submitted structure or its largest fragment to a broad reconstruction of ChEMBL 34. Each mapped receptor must have the same ChEMBL identifier. We then matched the original 3,566,701 events in order against a stream of the public archive. This made it possible to test stricter definitions of historical exposure. The following definition admits accepted concentration records up to 10 µM for Ki, Kd, IC50, EC50, AC50, Potency or XC50, plus explicit inhibition records of at least 50%. Only relations supporting the cutoff qualify. See [source fingerprints](orientation/endpoint-types.json).

A pair is “unlisted” when neither connectivity has qualifying evidence for this exact receptor under that definition. The classification is retrospective. It measures records in a reconstruction, with unknown coverage of the actual model training sets. PPB4 uses a later data release. This analysis cannot prove that any method trained on a particular pair, or that an unlisted pair is novel to every training source.

| Study | Unlisted active pairs | Composite hits | PPB3 hits | PPB4 hits |
|---|---:|---:|---:|---:|
| PKIS1 | 13 | 2 | 0 | 0 |
| PKIS2 | 2,661 | 555 | 399 | 378 |
| HotSpot | 986 | 174 | 15 | 12.67 |
| Gao | 1,742 | 271 | 1 | 0 |
| HMS | 4,116 | 379 | 233 | 242 |
| `kirhub` | 1,067 | 119 | 61 | 65 |
| **Excluding Gao** | **8,843** | **1,229** | **708** | **697.67** |
| All | 10,585 | 1,500 | 709 | 697.67 |

[Fixed-rank counts](orientation/fixed.tsv) preserve every slot and count tied hits fractionally. Excluding Gao gives +5.89 percentage points of unlisted recovery over PPB3 [4.84, 7.09] and +6.01 over PPB4 [4.93, 7.28] from [8,192 paired chemical-group resamples](orientation/paired.tsv). Restricting the comparison further to PKIS2, HMS and `kirhub` leaves 7,844 positives. AIGIS recovered 1,053 against 693 and 685, a gain of 4.59 points [3.65, 5.61] over PPB3. The earlier `first` policy recovered 1,007 and the historical dynamic expert recovered 1,096 on those panels. The specialist selected on PKIS1 therefore gives up some of this recovery. The sensitivity comparisons are exploratory.

PKIS1 contains 695 positives across 123 of 184 queries. The original proxy lists 682 positives, leaving 13 across ten chemical groups. Using the submitted connectivity alone lists 656. This small residual limits inference. The [reranked sensitivity](exposure/scores.tsv) removes listed entries from every list. It changes the task and stays outside the competitive register.

## Why omit Gao?

The 158-compound study measured residual activity. The scoring scale here is inhibition computed as 100 minus residual activity. The broad reconstruction admitted 62,171 records from this study with at least 50% residual activity. Interpreting those as strong inhibition would reverse their meaning. Across the measured intersection, just 2 of 25,548 associations listed only through this source exceeded the inhibition threshold. PPB3 placed 1,343 of those associations in 1,580 slots, PPB4 placed 1,445.17 and the composite placed 965. [Direction check](orientation/polarity.tsv) compares fixed scores and shows why an aggregate may be sensitive to this study. It does not establish the source of either competitor's prediction. The unchanged historical scores remain available.

## Endpoint sensitivity on H6

In a separate [six-screen preference analysis](../h6_prior/README.md), 35,085 choices have neither association listed under the potency-or-inhibition definition. The historical ordinary AIGIS predictor gets 63.23% of those choices right, versus 58.49% and 59.92%. Reweighting screens and panels equally gives 73.88%, 64.38% and 63.40%. One screen can reverse the latter PPB3 contrast. Narrowing the proxy to only Ki and Kd reverses both reweighted contrasts. The comparison depends on which records count as historical evidence. See [all sensitivity scores](orientation/selectivity.tsv) and [paired effects](orientation/preference.tsv).

These are retrospective, partly correlated development analyses. All intervals are nominal and omit model selection and multiplicity. The strongest follow-up would use harmonised exposure definitions, identical training sources and a prospectively fixed score policy.

## Matched access to unlabelled compounds

The [library experiment](libraries/README.md) applies the same nine mechanisms to every system. The 15% blend led with .290551 against .240829 and .196465 on the six-study transfer comparison, while PPB3 improved to .624966 on PKIS1.

## Can within-assay potency differences improve ranking?

The [comparison graph](../../studies/kinase/COMPETITION.md) removes a common molecule and assay effect before estimating each query's receptor preferences. The primary rule mixed a 15% anchored estimate with the receptor specialist. On PKIS1 it achieved .382246 MAP@10 against .391145 for that specialist, a change of −.008899 [−.021339, +.001253]. Changing historical target preferences to a permutation reduced the result by only .001264 [−.005903, +.008914]. The best new PKIS1 combination scored .390023. Neither result approaches PPB3 at .599805 or PPB4 at .413560.

Across all six screens the primary result of .285803 exceeded PPB3 and PPB4 by .050159 [.026750, .074910] and .099455 [.078011, .121733]. The earlier receptor specialist already led at .290186. The new strategy lost .004383 [−.008733, −.000690] against it. The broader advantage therefore predates the comparison graph. Receptor smoothing helped against one rewiring on PKIS1 but its .000663 gain over no smoothing was uncertain. Preserve the previous specialist.

[Scores](competition/scores.tsv) · [Paired effects](competition/paired.tsv) · [Strata](competition/strata.tsv) · [Run specifications](../../studies/kinase/competition.json)

## Historical response estimates

The [discriminant study](discriminants/README.md) tests whether chemical fingerprints benefit from a second, three-dimensional representation. It preserves the matched geometry control and reports the individual outcomes.

## Pairwise preference models

The [held-study pair models](preferences/README.md) improve the equal-study and PKIS1 results with different combinations. Their targets were compared on the full unmasked axis before evaluation.
