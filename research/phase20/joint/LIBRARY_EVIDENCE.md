# What does a supplied library add?

**With the same calibrated molecular evidence, the Joint rule raised pooled development MAP@10 from .663578 to .703233.** The first prediction returned 802 additional measured active targets and 152 additional measured weak targets. In the top ten it returned 817 additional active and 464 additional weak targets. Whether the second trade is worthwhile depends on screening costs. These are comparisons of historical report recovery. An unreported target is neither a verified inactive nor a verified new discovery.

## Inputs and selection

The Original axis has 2,117 eligible targets and ten final positions. Of 21,856 development molecules, 14 earlier and one later identity alerts were excluded before search and fitting. The earlier 3,518 use their own molecular model, receive no votes and do not vote for the 18,323 later queries. The 21,841 pooled rows contain 18,149 positive queries. All eligible molecules contribute to active (A) and measured weak (W) return counts. Preference averages measured active against weak rankings over 6,480 queries with both signs, giving half credit for an equal rank beyond ten.

The earlier and later molecular predictions were rebuilt from strings with separate histories and four omitted roles per period. Neither stage requires the globally tuned historical Original displays. For role k, a training example from role g used molecular evidence from a fit omitting k and g. An extra molecular correction used split training-group estimates of errors in the molecular forecast. It scored a core of 96 independently proposed targets plus 16 additions. The resulting 112 active-retrieval estimates were normalized to distribute one unit of credit. No score is a probability that a compound will bind at a particular concentration.

The linked-group design keeps the role being evaluated out of training. Each full later library contained only the eligible molecules of one role. Every smaller collection recomputed its own contacts and estimates. The library estimator sees fingerprint similarity, overlap of predicted target distributions and chemical neighbourhoods. It uses no peer measurements, paper IDs, group numbers or study dates in prediction. Score and method selection have used development results throughout. These results cannot establish prospective superiority on a new library.

## Operating choices

The first three rows isolate the contribution of library context to an identical starting forecast. Every row uses independent predictions for the earlier period. MAP averages precision at each retrieved active rank through ten, divided by the full number of known actives for that query. The table weights the two periods by their positive query counts.

| Later method | Pooled MAP@10 | A1 / W1 | A10 / W10 | Measured preference |
| --- | ---: | ---: | ---: | ---: |
| Calibrated molecular, `assigned` | .663578 | 11,233 / 1,325 | 17,928 / 6,893 | .782868 |
| One transfer, `assigned_once` | .700212 | 11,955 / 1,469 | 18,697 / 7,322 | .803864 |
| Two transfers, `assigned_relay` | **.703233** | **12,035 / 1,477** | **18,745 / 7,357** | **.809951** |
| Base protein estimator with the same graph, `relay` | .697349 | 11,944 / 1,601 | 18,344 / 7,583 | .759226 |
| New molecular estimate for speakers only, `speaker` | .704218 | 12,060 / 1,476 | 18,736 / 7,406 | .809046 |

The pooled paired change for `assigned_relay` over `assigned` is **+.039655 [.026038, .053273]**. Preference rose .027083 [.006449, .047717]. Compared with one transfer the change was +.003021 [−.000782, .006825]. Against the earlier relay it was +.005884 [−.001152, .012920]. These finer distinctions remain uncertain. The two-step choice offered more active returns and fewer weak returns than the earlier relay both first and at ten. Its improvement over that reference persisted after excluding the three most favourable groups. Three of four full roles improved.

The speaker-only variant had a slightly higher pooled point estimate. It lost to the symmetric method in every smaller layout. A control using molecular counts instead of the aligned chemistry correction reached .703818 pooled, including 85 more active and 34 fewer weak leaders than the symmetric method. It lost 275 active returns at ten. These findings support the usefulness of the supplied context. They leave the added value of a specific chemical correction unresolved.

## What changed in the ten?

On the later role libraries, the symmetric two-step treatment added 1,023 known active pairs and displaced 206 from the individual molecular ten. It also added 787 measured weak pairs and displaced 323. Against the earlier relay it added 540 active and 240 weak pairs while displacing 139 active and 466 weak pairs. The earlier forecasts were held fixed. All other moved pairs are unreported in the supplied evaluation data.

## Same molecules, different libraries

The molecular reference remains .653781 across all five layouts. Each comparison uses 18,323 later molecules, 14,631 of them positive. The fourth column gives the two-step increment over that same calibrated individual forecast. In a one-molecule library the released method returns exactly its individual prediction. The dispersed-96 comparison remains inconclusive.

| Supplied arrangement | One transfer | Two transfers | Paired change [95% interval] |
| --- | ---: | ---: | ---: |
| Whole omitted role | .699223 | .702971 | +.049190 [.032605, .065775] |
| Hash groups near 96 | .671402 | .672197 | +.018416 [.000665, .036167] |
| Hash groups near 512 | .687041 | .687489 | +.033708 [.010760, .056656] |
| Chemically close groups near 96 | .685890 | .687544 | +.033763 [.016776, .050751] |
| Chemically dispersed groups near 96 | .671699 | .672090 | +.018310 [−.001014, .037633] |

The graph searches up to 24 chemically similar distinct molecules and up to 24 additional molecules with related predicted target profiles. Alias groups speak once. The model for the probability of sharing any historical report uses group-omitted training examples. Relative weights are squared pair estimates. The maximum estimate, capped at .85, sets how much evidence is borrowed. A speaker can pass some of this weight onwards, retaining any portion that would return to the recipient or one of its aliases. The same edges are used for both the original and calibrated molecular estimates.

## Controls for candidate coverage and external scores

A separate direct-versus-Joint model held the first 48 molecular nominees fixed. The direct model scored each candidate using only the recipient. The Joint model included molecule-specific summaries of information from chemically related neighbours. All training forecasts omitted the evaluation role and, for training cases, their own role. The common-opportunity model moved from .636397 to .672522, an increase of .036125 [.025970, .046280]. All four later roles and all four smaller layouts gave a positive paired lower bound. Adding 16 peer proposals reached .674357, only .001835 [−.000236, .003906] beyond the common 48. The extra coverage alone did not explain the uplift.

A separate control applied the AIGIS library rule to archived molecular scores from other systems. AIGIS supplies the library extension. The original systems supply the underlying molecular scores. Excluding one conventional input missing from the shared comparison left 18,322 later molecules. Molecular training resources differ between systems. All three extensions used the same learned geometry weights and the same set of twelve distinct neighbours. The equal-weight vote combines the same dense score vectors.

| Matched later source | Alone | Equal vote | AIGIS learned vote | Change over equal vote [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| PPB4 maximum | .415930 | .507684 | .512703 | +.005018 [.002505, .007532] |
| PPB3 mean | .400924 | .471225 | .479153 | +.007928 [.004779, .011077] |
| ConPLex | .026078 | .035861 | .036511 | +.000649 [−.000128, .001427] |

Intervals use a paired group-level standard error for a query-weighted mean and a two-sided t critical value. They permit arbitrary dependence within a linked chemical component at fixed predictions. They do not account for all dependence between different groups in the same submitted collection, for comparison selection or for future library variation.

## Reproducibility

[The aggregate record](library_evidence.json) contains the displayed counts and comparison statistics, each with a receipt digest for the underlying private assessment. It has no molecular records, individual scores, held outcomes or model weights. Run `python -B test_library_evidence.py` in this directory to check the digest, period and role aggregation, individual prediction invariance across layouts, and active and weak additions and displacements. This reproduces the arithmetic using the aggregate record. Recomputing model forecasts requires the separate authorized assets.

The private 22-input integration check admitted 14 positions and 12 distinct voters. Compiled and direct geometry gave identical orders, with 9,200 checks each across repeated inputs, changed batching, reversed requests, isolated queries, additional alias alerts and all-blocked inputs. No assay result entered that check. New molecules use the mean over fitted roles and must pass the applicable historical identity screens before submission.
