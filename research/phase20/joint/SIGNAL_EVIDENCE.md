# Does the molecular protein signal survive library voting?

**On the same 18,323 later development molecules, correctly assigning historical protein relationships added .004373 MAP@10 to Independent Prediction. After two rounds of Joint voting the difference was −.000700.** The paired change in this advantage was −.005073 [−.008716, −.001430]. The comparison changes the molecular forecasts. The common voting graph can itself use protein evidence, so this test cannot establish the value of removing all protein information from the system.

## Paired comparisons

Every run used the same 2,117 eligible targets and ten returned slots. Each of four held roles formed its own supplied library. MAP@10 averages over 14,631 molecules with a recorded active, using each molecule's full active count in the denominator. Preference is the fraction of active–weak pairs correctly ordered, averaged over 6,119 mixed queries with targets absent from the ten tied beyond them. A/W counts cover all eligible queries, with A denoting a confirmed active and W a measured weak response. Unreported pairs count as neither.

| Molecular evidence | Independent MAP | Joint MAP | Independent A1 / W1 | Joint A1 / W1 | Independent A10 / W10 | Joint A10 / W10 |
|---|---:|---:|---:|---:|---:|---:|
| Direct | .662520 | .708006 | 9,028 / 1,392 | 9,765 / 1,553 | 13,794 / 6,406 | 14,465 / 6,866 |
| Protein | .668001 | .707565 | 9,081 / 1,388 | 9,726 / 1,547 | 14,008 / 6,706 | 14,524 / 7,130 |
| Matched reassignment | .663628 | .708265 | 9,049 / 1,390 | 9,752 / 1,547 | 13,806 / 6,592 | 14,520 / 7,112 |
| Panel | .666975 | .709630 | 9,099 / 1,382 | 9,792 / 1,600 | 13,896 / 6,676 | 14,534 / 7,213 |
| Protein and panel | .671065 | .711183 | 9,127 / 1,370 | 9,772 / 1,553 | 14,113 / 6,708 | 14,641 / 7,112 |
| Reassigned plus panel | .668069 | .709961 | 9,110 / 1,382 | 9,812 / 1,607 | 13,919 / 6,618 | 14,533 / 7,084 |
| Full retained | .671951 | .710858 | 9,108 / 1,370 | 9,751 / 1,577 | 14,199 / 6,687 | 14,687 / 7,109 |

Each row below compares aligned protein evidence to a reassignment among receptors with similar historical frequency. The interaction subtracts the Independent difference from the Joint difference for each molecule. The paired 95% intervals account for linked groups using a group-based standard error and Student's t reference. They are descriptive across these exploratory development comparisons, with no adjustment for testing several variants.

| Molecular input and proposal count | Independent ΔMAP | Joint ΔMAP | Interaction | Joint ΔA1 / ΔW1 | Joint ΔA10 / ΔW10 |
|---|---:|---:|---:|---:|---:|
| Protein, 112 | +.004373 [+.000963, +.007783] | −.000700 [−.004794, +.003393] | −.005073 [−.008716, −.001430] | −26 / +0 | +4 / +18 |
| Protein, 96 | +.006111 [+.002195, +.010026] | +.000791 [−.003894, +.005477] | −.005320 [−.009049, −.001590] | −20 / −5 | +66 / +74 |
| Protein with panel, 112 | +.002997 [−.000147, +.006140] | +.001223 [−.003554, +.006000] | −.001774 [−.005121, +.001573] | −40 / −54 | +108 / +28 |
| Protein with panel, 96 | +.004024 [+.000697, +.007352] | +.000647 [−.004146, +.005440] | −.003377 [−.006973, +.000220] | −61 / −50 | +114 / +62 |

The protein comparison added 32 active and removed two weak leaders on the Independent route. It added 202 active and 114 weak hits at ten. After voting, the 124 active gains at ten came with 120 displacements, and 369 weak gains came with 351 displacements. The four whole-role Joint MAP differences were −.008695, −.000373, +.002379 and +.004040. The protein advantage was smaller after voting in each role. Excluding the previously influential large component gave +.004042 for Independent and −.000737 for Joint.

With the co-observation panel included, the Independent comparison added 17 active and removed 12 weak leaders. At ten it gained 194 active and 90 weak hits. After voting, 177 active gains and 69 displacements produced a net 108 additional active hits at ten, but 40 active leaders were lost. Removing the three components with the largest positive contributions changed that Joint MAP difference from +.001223 to −.001271. This sensitivity and the intervals make a general benefit uncertain.

## How library composition changed the contrast

The same predictions were regrouped within role. Contacts were recomputed separately in each supplied collection. Counts below give approximate numbers of distinct voters per collection. Both columns compare Joint MAP for 112 proposals against the corresponding molecular reassignment.

| Supplied collection | Protein ΔMAP | Protein with panel ΔMAP |
|---|---:|---:|
| Whole roles | −.000700 [−.004794, +.003393] | +.001223 [−.003554, +.006000] |
| Random 96 | +.002561 [−.000336, +.005458] | +.003553 [−.002141, +.009246] |
| Dispersed 96 | +.002278 [−.000487, +.005043] | +.004879 [−.001229, +.010988] |
| Chemically close 96 | +.001994 [−.001666, +.005653] | +.003143 [−.000836, +.007121] |
| Random 512 | +.000092 [−.002855, +.003040] | +.006423 [−.005713, +.018560] |

Smaller, roughly 96-owner collections gave positive point estimates in all three layouts. Each interval spans zero. These layouts reuse the same molecules and cannot be counted as independent replications.

## Pooled results on both periods

One later identity alert and 14 earlier alerts were excluded throughout. The earlier 3,518 eligible molecules had identical, earlier-only Independent protein answers in every row, with MAP@10 of .704325. The pooled comparison uses 21,841 molecules, 18,149 positive and 6,480 mixed. All changes arise in the later period.

| Molecular evidence | Independent MAP | Joint MAP | Independent preference | Joint preference |
|---|---:|---:|---:|---:|
| Direct | .670624 | .707293 | .755068 | .771429 |
| Protein | .675042 | .706937 | .750878 | .764914 |
| Matched reassignment | .671517 | .707501 | .752482 | .770197 |
| Panel | .674215 | .708601 | .760804 | .771839 |
| Protein and panel | .677512 | .709854 | .765451 | .780694 |
| Reassigned plus panel | .675097 | .708868 | .764907 | .779824 |
| Full retained | .678226 | .709592 | .771684 | .788771 |

The protein-plus-panel Joint variant exceeded the retained reference by .000262 [−.002003, +.002527] pooled. Its preference fell from .788771 to .780694. This evidence supports retaining the existing [Tanimoto comparison](TANIMOTO_EVIDENCE.md) as the reference.

## What changed in the forecasts

The molecular stage used eight common historical carrier scores and six inputs for target relations. Direct uses receptor-local chemistry. Protein combines sequence, protein language models, family, molecular function and pathway information. Panel uses historical co-observation. The combined inputs use 55% protein and 45% panel, alongside the separate channels. Full retained includes both the aligned and reassigned inputs. Repeated channels in restricted variants preserve the model dimensions. They supply no new observations.

Restrictions were applied before normalizing the scores, counting frequencies or generating the 96 main and 16 additional nominees for each estimator. Each condition refit its 170-tree molecular estimator with the same seeds and group exclusions. Predictions for a held role excluded that role from training. Training examples for its estimator used role pairs that excluded both the receiving role and the example's own role. The 96 sensitivity truncates each condition to its first 96 offers.

The [shared-report learner](PAIR_TRAINING.md) and all features used to connect molecules were common to all seven conditions. Joint Prediction varied the distribution of scores passed between molecules over this fixed graph. The scoring step used no publications, assay labels or group identifiers from the supplied molecules. Each chemical identity could vote once, with self and alias returns excluded. Molecules without trusted neighbours kept their Independent order. We used the held forecasts only after model fitting and verified the retained controls against every target position in all five layouts.

This analysis followed inspection of Independent results. All evidence comes from development data. The [aggregate records](signal_evidence.json) include the matched scores, contrasts, role summaries and sensitivity checks. Run `python -B test_signal_evidence.py` alongside `extension_evidence.json` for a standard-library check of the two reference controls, cohorts, count changes and interactions.
