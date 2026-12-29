# Independent carrier baseline

The development calibration audit found that a forecast computed with one fold omitted can still depend on policy weights selected over all folds. This experiment removes that dependency completely. It uses the 2,117-receptor retrospective catalogue, the predeclared 4,581 admissible role-zero queries and the other three roles for fitting. It is a new development model. Its design has been informed by other development experiments. It cannot serve as independent validation.

## Before fitting

[Carrier extraction](carrier20.py) uses the historical-only counts, identities and role bit fields in the admission study's five-view census (private archive, `../admission/CURVE.md`). It reads six fields from the historical library, never that study's models, forecasts or query-specific tables. Representatives are unique primary fingerprints. Repeated recordings of the same target combine by bitwise OR. The signed view gives precedence to unopposed C/P23 labels. A conflict does not become a negative. W is a secondary signed source and B contributes unsigned coverage. These historical products have different cutoffs. They do not constitute a reconstruction of a particular publication date.

* Fit on the 13,742 other-role molecules with explicit group and primary-identity exclusion. The exposure loss is the mean negative log probability of a recorded target under a 2,117-way distribution. A positive-only loss uses active targets and ignores queries with no active. No unreported target is assigned a measured weak label.
* Compare unsigned coverage with true and within-receptor shuffled signs. The shuffle preserves sign marginals and source strata. Condition on the measured pairs separately for weak-versus-active discrimination. Keep the multiplicity of each query and a capped contribution for large study groups. No reviewed rankings, old receiver proposals, selected policies or fitted phase XV–XIX heads are admitted.
* Recompute the entire 4,581-query role from SMILES on CPU. Reject uncleared identities and exact primary matches. Compare all 2,117 receptors for every molecule before any truncation. Validate single, reordered and repeated input agreement. Store exact orders before reading measured outcomes.
* Report AP at ten over positive queries with all active targets in the denominator. Include rank-one and top-ten active and weak records over the entire role, the unmeasured portion, movement by group, and paired group-level uncertainty. A change in unjudged entries is distinct from improved measured sign.

The public control [scan driver](carrier_probe20.py) writes unlabelled molecule-derived features to temporary compute storage for cohort checks. Live prediction accepts raw structures directly and computes the same fields without a cohort file.


## Result from molecules

| Evidence | MAP@10 | Hit@1 | Active / weak at 1 | Active / weak at 10 |
|---|---:|---:|---:|---:|
| Nearest historically active ligand, no fit | .61742 | .56231 | 2,080 / 309 | 3,205 / 1,646 |
| Active-target training, exposure features alone | .65953 | .59070 | 2,185 / 401 | 3,377 / 1,862 |
| Same objective, reassigned historical signs | .66973 | .60827 | 2,250 / 389 | 3,415 / 1,753 |
| Same objective, original signs | .68549 | .63882 | 2,363 / 302 | 3,418 / 1,617 |
| Equal mixture of list and report-conditional scores | .68625 | .63504 | 2,349 / 323 | 3,436 / 1,768 |

All methods used the same 4,581 molecules in 330 groups after excluding the one recorded alias alert. MAP and Hit@1 use the 3,699 queries with at least one active. The full panel contains 4,305 active and 3,438 weak associations. For the original signs, 1,916 of 4,581 leading predictions and 40,775 of 45,810 displayed positions were unmeasured. Reassigning historical signs changed 1,158 leaders. Restoring the true signs recovered 113 more active and 87 fewer weak leaders. The paired MAP difference was +.01576 with a group-clustered 95% interval from −.00122 to +.03275 on the 264 positive groups. Omitting any single group kept this difference above +.01066. In the 258 distant positive cases the MAPs were .41886 and .40754, but active recovery at ten fell from 145 to 138. These are descriptive subgroup checks.

The separate sign head compared only the recorded measurements. On 1,589 mixed queries in 68 groups it ranked the active above the weak with mean within-query AUROC .83620, versus .65622 with reassigned evidence. The corresponding paired interval was +.01073 to +.34924. Removing the largest group reduced the gain from .17998 to .06136. This and the .00076 MAP difference of the mixture over the signed list do not warrant replacing the original ranker. The stand-alone carrier model provides an auditable comparator and a source of measured-response evidence.

[Aggregate panels](evidence/carriers.tsv) and [paired comparisons](evidence/carriers_summary.json) come from a separate reader after issuance. Only the receptor axis, historical bank and ordinary profiles are common to extraction and fitting. Training can use the approved other-role measurement files. The serving function requires no such files.

## Reproduction

* CX3 342706 generated all 4,581 census rows from structures in 211 s. All 22,905 fingerprint views matched the declared source. The [gradient test](carrier_loss20.cpp) preceded [other-role fitting](carrier_fit20.py) in jobs 342727–342730 on 29,091,814 molecule–receptor records per fit. Job 342774 issued all methods in 58 s and checked 12 probes against singleton, reordered, repeated and changed chunk-size predictions. Only job 342781 evaluated the issued predictions.
* Use [Predictor](carrier_live20.py) from release `2089cc03377a7655`, with the `model.json` and model text files issued under `results/native/nCleanRank/2089cc03377a7655/342774.pbs-8`. The model manifest SHA-256 is `e4cc1524c53fa711a8de922de78e5000a3c386000283d35705760d5845baa126`. The separately pinned historical bank manifest starts with `ee24bdd56652`. Its raw and neutral identity clearance is mandatory. The caller supplies an approved boolean per molecule. The predictor independently denies primary fingerprint collisions.
* Use `rank, logits = Predictor(package, pin, threads=6).predict(smiles, clear, top=10)` with a sequence of molecules. The returned `rank['assigned']` contains original human receiver indices. The raw score `logits['assigned_sign']` has one column per entry in the model's sorted `eligible` vector. Ties break by ascending original receptor index. Scores do not estimate affinity.
