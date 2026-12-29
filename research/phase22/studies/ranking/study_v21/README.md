# When do more distant library members help Joint Prediction?

Phase XXII · 29 December 2026 · Earlier-trained calendar models · Exploratory development study

**Distant chemical neighbours improved ordering in large libraries.** Keeping the nominations fixed, the gain in MAP@10 was +.01537 in the framework-screened analysis and +.01427 in the ordinary dated analysis. It largely disappeared in libraries of about 96 owners. The calibrated scorer itself still helped those small libraries. These are experiments with an earlier information cutoff. They have a separate baseline from the strongest AIGIS predictor.

## Design

We use the 18,323 later open development molecules after the original identity veto. All compete on the same 2,117-protein axis. MAP@10 and recall average over 14,631 molecules with actives. Top-ten preference averages over 6,119 with both signs, treating two absent targets as tied. Contact counts cover the full roster. The internal key 2024 identifies this later roster. It does not certify a publication year for every measurement.

- **Dated** uses prior assay information through 2022 for the receiver and historical donors. The entire 2023 first-report population stays out of those models.
- **Guard** also excludes known shared chemical frameworks from both query clocks. The original historical screen retains 426,164 of 440,759 components. The 2023 first-report exclusion then covers both raw and representative framework assignments. Both systems retain contemporary biological annotations. Conflict resolution and data availability are retrospective.
- **Calibration** uses 30,900 of 32,666 historical 2023 first reports. Eligibility requires a consistent raw debut year, known matching raw and representative frameworks, and an allowed chemical group. The two learners use identical training rows from the expanded candidate pool. The 85-feature model observes ordinary neighbourhood information. The 168-feature version also observes less similar peers and interactions between channels. Both use separate 215-round boosted trees for reported active incidence, reported weak incidence and activity divided by the molecule's historical active count. Unreported candidates count as neither reported class. They are never assigned a measured weak label. A zero for a reporting endpoint need not mean biological inactivity.
- **Peers** are 24 distinct other chemical owners from the same library. Aliases share an owner. Affinity combines five fingerprint Jaccard values as .15 times their sum, plus .10 times the minimum and .15 times the maximum. Softmax weights use 22 times affinity. The ordinary graph takes the closest 24. The distant graph takes the closest 24 with affinity strictly below .50. Both see the same leave-owner-out receptor prevalence. The ordinary menu is the union of eleven fixed ten-target rules. The expanded menu adds the distant rules. The ordinary-only learner also trains on the expanded examples, which makes this a controlled comparison of access to the extra features.

## Ranking and nomination

The product rule scores each target by the geometric mean of the predicted active incidence and inverse-count-weighted activity. The weak-aware rule subtracts .12 times predicted weak incidence.

| Earlier model | Ordinary fixed Joint | Calibrated ordinary menu | Extra features, same menu | Extra features and menu | Weak-aware, expanded |
|---|---:|---:|---:|---:|---:|
| Guard | .546017 | .547633 | .563004 | .565290 | .562384 |
| Dated | .578898 | .577434 | .591706 | .593192 | .587405 |

With the menu held fixed, the Guard gain of +.01537 [.00859, .02298] includes a net 340 more active first choices. Exact AP credit from retained actives contributes +.01476. Incoming actives add .00120 and departures cost .00060. Dated gains +.01427 [.00856, .02056], including +.01416 from retained actives and 315 more active first choices. These accounting terms include interactions with other ranks. They do not isolate the effect of an individual swap.

Opening distant nominations increases the Guard menu ceiling from 12,241 to 12,782 measured active contacts, yet adds only +.00229 [−.00075, .00549] to MAP. Dated rises from 12,592 to 13,082 reachable actives and gains +.00149 [−.00048, .00373]. The dominant observed benefit comes from ordering. In the subsets where the two fixed message leaders disagree, Guard improves .26812 → .29641 on 4,113 positive molecules and Dated .29459 → .32967 on 3,819. The disagreement can be identified before outcomes are available.

### Does any second set of votes work?

The following controls hold the trained 168-feature model, ordinary nominees, receiver, library prevalence and contact count fixed. Random controls draw 24 distinct other owners below .50 and reuse the genuine distant path's exact weights. We average three draws per molecule. Ranks 25–48 with matched weights use those same weights. All entries are MAP@10.

| Input to the second channel | Guard | Dated |
|---|---:|---:|
| Repeat nearest 24 | .546575 | .576824 |
| Ordinary ranks 25–48 | .551721 | .581179 |
| Ranks 25–48 with matched weights | .552019 | .581276 |
| Random under .50 with matched weights | .542788 | .572608 |
| Closest under .40 | .555895 | .587114 |
| Closest under .50 | **.563004** | **.591706** |
| Closest under .60 | .559841 | .590182 |

The genuine channel beats matched random contacts by +.02022 [.01329, .02808] and +.01910 [.01195, .02722]. Against matched ranks 25–48 the gains are +.01098 [.00635, .01644] and +.01043 [.00652, .01489]. Estimates versus a .60 cutoff still include zero. These substitutions test a model fitted using .50. Refitting at other thresholds could change their relative performance.

### Library size

The four original libraries contain 4,321–4,432 owners each. We repartitioned each library three times at each smaller size without mixing owners from different original libraries. Each comparison averages partitions per molecule. Direct size interactions resample the same chemical groups in both sizes.

| Owner count | Libraries per draw | Added feature effect, Guard | Added feature effect, Dated |
|---|---:|---:|---:|
| 4,321–4,432 | 4 | +.01537 [.00859, .02298] | +.01427 [.00856, .02056] |
| 369–400 | 46 | +.00316 [−.00059, .00703] | +.00514 [.00099, .01000] |
| 95–97 | 183 | −.00079 [−.00572, .00325] | −.00022 [−.00378, .00313] |

The large-minus-small interaction is +.01616 [.00908, .02480] for Guard and +.01449 [.00879, .02180] for Dated. Fewer close neighbours explain only part of this contrast. Among 9,033 positives with a close neighbour in the large library and at least one small draw, restricting the small estimate to those eligible draws gives +.01929 [.00924, .03284] and +.01329 [.00525, .02475]. When no peer reaches .50, the two sets of messages are identical. The two separately fitted trees can still disagree.

The complete weak-aware transfer improves fixed Joint in the smallest libraries by +.01828 [.00877, .02786] Guard and +.01598 [.00669, .02641] Dated. Changes at ten average +316 active and −160 weak, and +309 active and −667 weak, respectively. At this scale most value comes from calibration already available to the ordinary graph.

## Balancing weak returns

In the four original Guard libraries the product rule gained 103 actives and 152 weak returns at ten. The weak-aware rule instead gained 6 actives and removed 893 weak returns relative to fixed Joint. It improved recall by .00387 and preference by .01658. Its MAP gain was +.01637 [.00441, .02989]. On the 2,278 molecules with multiple actives it lost .01393 [−.03493, .00707]. This is a meaningful limitation.

A later sensitivity tested twenty further choices on the same open roster. Its primary saturation rule reached .565127 Guard and .592865 Dated. An exploratory rule subtracting .06 times weak incidence and adding .012 times reciprocal ordinary-message rank reached .565447 and .593044. The rank term vanishes for a missing target. Relative to fixed Joint this gained 387 and 308 active leaders, and changed active / weak contacts at ten by +92 / −179 and +119 / −186. Leaving each whole library out of scoring gives MAP gains ranging from +.01618 to +.02156 and from +.01166 to +.01534. Four libraries cannot establish precise uncertainty over new libraries.

The separate v14 archive scored .830356 on the later roster under different training conditions. Applying the earlier product rule to positions 4–10 of that order, retaining positions 1–3, lost .000576 Guard and .000404 Dated. The archived positions serve only this diagnostic. They never act as a feature or expanded nomination in the calendar results. Do not promote the calendar rule to the production predictor.

## Reading the evidence

Nominal 95% intervals use 4,096 paired resamples of chemical groups at fixed library membership for the primary comparisons and size interactions. The subgroup and AP decomposition tables give chemical-group sandwich intervals. Correlated peers across groups, fitting variability and selection across policies remain limitations. Dated and Guard share the later outcome roster and cannot count as two independent replications.

- [Study definitions](../../../evidence/ranking_distance/evidence.json) and [fit receipts](../../../evidence/ranking_distance/fits.tsv) bind the input roster and the historical calibrations.
- [Peer controls](../../../evidence/ranking_distance/peer_effects.tsv) use reference minus comparison. [Resized effects](../../../evidence/ranking_distance/resized_bootstrap.tsv) use second minus first. Contact effects in these tables are per eligible molecule.
- [Size interactions](../../../evidence/ranking_distance/interactions.tsv) use full minus reduced. The condition named reduced_only means the two graphs coincide only in the reduced library. The condition named both requires a close neighbour in both sizes.
- [Decomposition](../../../evidence/ranking_distance/decomposition_subgroup.tsv) reports retained + entered − left. D, N and F in the companion attribution table refer to receiver, nearest and distant orders. Leader overlaps can count in more than one category.
- [Trade-offs](../../../evidence/ranking_distance/policies_effects.tsv) include the exploratory prior and every alternative. [Full operating points](../../../evidence/ranking_distance/transfer_operating_points.tsv) also include separate static receptor controls. Those use through-2023 fits and same-CPU perturbations. The initial cross-device replay exceeded its .5% position tolerance on both models, with 1,011 and 1,057 differences out of 183,230 positions. These rows remain a sensitivity analysis only. The calendar and network labels there distinguish Independent Prediction and Joint Prediction.

Run `python -B verify.py` in this directory to verify the public source chain, aggregate counts, effect arithmetic and actual forecast controls. Re-execution requires private inputs and weights. Reserved evaluations remained closed.
