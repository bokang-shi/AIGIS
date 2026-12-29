# Molecular calibration and library voting

**On the same 21,841 eligible Original development molecules, the Tanimoto model reached .678226 MAP@10 on its own and .709592 with two rounds of library voting.** The difference was +.031366, with a paired 95% group interval of [.021351, .041380]. Voting returned 643 additional measured active leaders and 207 additional measured weak leaders. The second round alone contributed an uncertain +.000515 [−.001651, .002682] versus one round. A single vote remains a useful alternative when a weak first return costs more than another candidate at ten.

## What was held fixed

The 2,117 eligible protein targets, ten final slots, periods and exclusions match the [previous development comparison](LIBRARY_EVIDENCE.md). Four group omissions per period kept a molecule's connected group out of its own model. One later and 14 earlier identity alerts were excluded before scoring. The earlier period always used the same independent molecular forecasts, with 3,518 eligible and positive queries and MAP@10 of .704325. There was no cross-period transfer. The later period had 18,323 eligible, 14,631 positive and 6,119 mixed-sign queries. The pooled totals were 21,841, 18,149 and 6,480 respectively.

The molecular learner uses five 2,048-bit fingerprint views. It computes the mean Tanimoto similarity, averages that value with its cube and applies ridge regression to known reporting and response patterns. This replaces an earlier random projection. The 96 core proposals stay fixed. Each molecular calibration can nominate 16 additions. A role-specific learner ranks the resulting 112. Training examples came from the other roles with double omissions in the evidence used for those examples. Prior and new regressions differ in their support as well as their kernel. A comparison of the two cannot identify which design choice caused a change.

The calibrated margins are transformed by a sigmoid and normalized to one unit of retrieval credit per query. The [shared-report algorithm](PAIR_TRAINING.md) estimates how likely two molecules are to share a recorded target of either sign. It builds contacts only within the supplied library using chemistry and overlap of molecular predictions. No recipient or peer assay, study label or publication ID enters voting. We kept the graph fixed when changing the transported scores. Each eligible chemical identity may speak once. The graph prohibits a molecule or an alias from voting for itself, including via a second contact. With no eligible neighbours, retain the independent answer. No further learner was fitted to the final held-role ranks.

## Paired results

The first column of scores covers the 18,323 later molecules. The rest of this table pools both periods. MAP@10 averages the precision contributions of known active returns up to rank ten, divided by each positive query's full known active count. A/W counts use all eligible queries. A is a recorded active and W a measured weak response. A missing report counts as neither. Preference is the average fraction of active–weak pairs correctly ordered on mixed queries, with absent targets tied beyond ten.

| Method | Later MAP@10 | Pooled MAP@10 | Pooled A1 / W1 | Pooled A10 / W10 | Pooled preference |
|---|---:|---:|---:|---:|---:|
| Direct protein, independent | .639989 | .652460 | 10,978 / 1,369 | 17,619 / 7,058 | .747044 |
| Direct protein, two votes | .695672 | .697349 | 11,944 / 1,601 | 18,344 / 7,583 | .759226 |
| Projection, independent | .653781 | .663578 | 11,233 / 1,325 | 17,928 / 6,893 | .782868 |
| Projection, two votes | .702971 | .703233 | 12,035 / 1,477 | 18,745 / 7,357 | .809951 |
| Tanimoto, independent | .671951 | .678226 | 11,479 / 1,399 | 18,095 / 7,031 | .771684 |
| Tanimoto, one vote | .710219 | .709077 | 12,130 / 1,568 | 18,511 / 7,407 | .785709 |
| **Tanimoto, two votes** | **.710858** | **.709592** | **12,122 / 1,606** | **18,583 / 7,453** | **.788771** |
| Tanimoto, core 96 only, two votes | .706229 | .705860 | 12,062 / 1,603 | 18,517 / 7,455 | .787717 |
| Count-based control, two votes | .711348 | .709987 | 12,148 / 1,538 | 18,436 / 7,477 | .777190 |
| Rotated-response control, two votes | .691301 | .693825 | 11,900 / 1,587 | 18,211 / 7,686 | .757309 |
| Equal ensemble, two votes | .711978 | .710494 | 12,115 / 1,567 | 18,807 / 7,424 | .800581 |

The primary two-vote Tanimoto comparison changed 3,741 leaders relative to its own independent input. Among 67,218 top-ten substitutions, 732 known actives entered and 244 were displaced, for a net 488. Measured weak returns increased by 422, with 737 entering and 315 displaced. The mixed-sign preference change was +.017087 [−.006959, .041133]. This supports retrieval gains more clearly than better discrimination between known active and weak targets.

Against the previous projected two-vote method, pooled MAP improved +.006359 [−.002963, .015681]. A gain of 87 active leaders came with 129 more weak leaders. The top ten lost 162 actives and gained 96 weak returns. Most lost actives were in the low-similarity stratum. This comparison favours different methods depending on the screening objective.

The 16 additions mattered. Allowing them improved pooled MAP by +.003732 [.000801, .006663] against the same Tanimoto scores restricted to the common 96. The main method also beat the response rotation by +.015767 [.006619, .024914]. Its contrast to the count-based control was −.000395 [−.004822, .004032]. These controls do not establish that the sign-specific correction explains the gain.

## Changing the supplied library

Each later role forms a separate complete library. Split layouts rebuild all contacts within smaller collections of approximately the stated owner count. Full role and smaller collection results are repeated measurements on the same later molecules. The earlier forecast is kept independent throughout.

| Later supply | Projection with two votes | Tanimoto with one vote | Tanimoto with two votes | Equal ensemble with two votes | Tanimoto two-vote gain over projection [95% interval] |
|---|---:|---:|---:|---:|---:|
| Full roles | .702971 | .710219 | .710858 | .711978 | +.007888 [−.003793, .019568] |
| Random 96 | .672197 | .683381 | .684474 | .684880 | +.012277 [.002058, .022496] |
| Random 512 | .687489 | .697613 | .697426 | .698492 | +.009937 [−.002741, .022615] |
| Chemically close 96 | .687544 | .695269 | .694323 | .696413 | +.006779 [−.006341, .019898] |
| Dispersed 96 | .672090 | .683130 | .683730 | .684665 | +.011639 [.001152, .022126] |

All four full-role point estimates improved against the earlier projection. Removing the three most favourable linked groups left a +.004738 improvement. After removing the previously identified 457-member component, the later difference was +.009916 [−.001578, .021411]. The low-similarity stratum below .50 gained +.012966 [−.010393, .036325] but lost 214 actives at ten. The higher-similarity stratum gained +.003612 [−.002911, .010135] and recovered 52 additional actives at ten.

## Additional ensemble

A secondary comparison aligned both distributions by raw receptor ID and averaged them equally before sending and receiving votes. Relative to Tanimoto alone with two votes, pooled MAP changed by +.000902 [−.003387, .005192]. It lost seven active leaders and saved 39 weak leaders. At ten, the net gain of **224 actives** came from 263 additions and 39 displacements. The net saving of 29 weak returns came from 103 additions and 132 displacements. The point estimate improved in all five layouts, but only two of the four complete roles. This warrants an optional offline comparison, without requiring both molecular calibrators for routine use.

## Interpretation and reproducibility

The intervals use paired query effects clustered over linked components and Student quantiles. There are 1,050 contributing later groups and 3,394 in the pooled comparison. The intervals condition on fixed forecasts and group assignments. They do not adjust for exploratory method selection or account for all dependence created by the shared libraries. These are development results on a previously inspected cohort, with no globally tuned historical nomination lists. The model used for a genuinely new request averages eligible fitted roles and requires independent chemistry checks against both historical and development identities.

[tanimoto_evidence.json](tanimoto_evidence.json) contains only aggregates. Its SHA-256 is `9e7073cf1936bbc7ae124961e3ac6ec4c90cda76973544d2696573818fb9dc9d`. Run `python -B test_tanimoto_evidence.py` with [library_evidence.json](library_evidence.json) in the same directory to verify the earlier forecast, exact score and movement arithmetic, complete role coverage and invariance of the molecular-only controls across layouts.
