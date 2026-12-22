# Pre-proteome checkpoint

**22 December 2026 · Architecture v1.0 · Grouped development results**

[Architecture](architecture.md) · [Run and recover](../research/hpc/review.md) · [Aggregate metrics](pre-proteome-results.json) · [Proteome plan](proteome-plan.md)

Keep the original adapted predictor as the default and as the recovery reference. The strongest balanced fitted configuration adds a two-bank review. Use it explicitly with its matching weights. The review improved the saved development rankings in both prediction modes. The development population informed model selection, including the choice of fitted instances. Independent confirmation remains outstanding.

## Development results

All models used the same 2,637-protein axis and 2,117 eligible proteins. The later 18,324 queries are grouped into 1,322 groups across four held-out folds. Only those queries receive the new review. Each comparison carries forward its own unchanged earlier 3,532 predictions. There are 18,164 positive-bearing queries in the pooled 21,856 and 14,632 in the later cohort.

| Mode and configuration | MAP@10 | Hit@1 | Recall@10 | Active entries | Measured weak entries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent · adapted reference | 0.751925 | 0.713059 | 0.851208 | 19,363 | 7,723 |
| Independent · full refit alone | 0.751581 | 0.712728 | 0.850642 | 19,349 | 7,743 |
| **Independent · two-bank review** | **0.753735** | **0.716362** | **0.851983** | **19,387** | **7,662** |
| Joint · whole fold, balanced display | 0.791518 | 0.766131 | 0.877850 | 19,941 | 8,462 |
| **Joint · same order with review** | **0.791596** | **0.766131** | **0.877860** | **19,942** | **8,349** |
| Joint · whole fold, adaptive extended | 0.788714 | 0.762112 | 0.872591 | 19,806 | 7,182 |
| Joint · same adaptive order with review | 0.788801 | 0.762112 | 0.872692 | 19,808 | 7,166 |

Average precision sums precision at each active position through rank ten, divided by all recorded active targets for that query. MAP@10 averages this value over queries with a recorded active. Hit@1 and Recall@10 use those same queries. Entry counts use every query, including those with no recorded positives. Unmeasured targets remain unknown. The two modes have different information available at prediction time.

### Independent Prediction

The complete refit loses 14 active entries and adds 20 measured weak entries when it replaces the adapted model. It is more useful as a second opinion. Approximately 89.1% of the 48 candidates per query match across the banks. Alignment uses protein identity, irrespective of column order.

| Later-cohort comparison | Pooled MAP@10 | Change in first hits | Change in active entries | Change in weak entries |
| --- | ---: | ---: | ---: | ---: |
| Full-bank set score, order only | 0.752538 | +16 | 0 | 0 |
| Adapted attention, order only | 0.752863 | +44 | 0 | 0 |
| Combined order alone | 0.753630 | +60 | 0 | 0 |
| Admission alone | 0.752040 | 0 | +22 | −56 |
| Combined order and admission | 0.753735 | +60 | +24 | −61 |

An alternative without the pairwise first-place comparison reached 0.753823. It lost first-place hits in one fold and improved measured preference less. The retained configuration trades a small amount of selected MAP for broader support. Another recovery-focused combination gained 32 active entries but lost two sparse-target hits. These alternatives remain diagnostic assets.

- **First place.** Of 195 changed leaders, 71 moved from a missed active to a hit and 11 went the other way. The net changes by fold were +5, +4, +43 and +8. The largest single group contributed +30. Every fold improved MAP, but the size of the effect is concentrated.
- **Membership.** Of 5,461 substitutions on 4,956 molecules, 43 introduced recorded actives and 19 removed them. Measured weak entries fell by 61 while unknown entries increased by 37. Active hits moved by −3 at ranks 1–5 and +27 at ranks 6–10. Sixteen more molecules had at least one active in the returned ten.
- **Coverage.** The number of different active proteins recovered rose from 780 to 783 out of 935 with recorded positives. With equal weight per positive-bearing protein, active recovery rose from 0.714028 to 0.715638. Recovery for targets with historical support 6–25 rose from 1,019 to 1,021 out of 1,273. The zero and 1–5 support bands gained no hits.
- **Hard cases.** MAP rose from 0.614311 to 0.616690 on 1,204 positive queries distant from the reference library and from 0.521415 to 0.524299 on the 904 also distant from the second library. Both cutoffs are below 0.35 similarity. Article-source MAP rose from 0.616029 to 0.617091 among 1,404 positive queries, with one fewer active and seven fewer measured weak entries across the article subset.
- **Measured preference.** On 11,082 active–weak comparisons, weighted equally across studies and then panels, accuracy rose from 0.816369 to 0.819017 with the frozen tie fallback. With tied rankings given half credit the change was 0.794395 to 0.797124.

Paired resampling of the 1,322 later-cohort groups with 6,000 draws gave descriptive 95% intervals for changes in MAP@10 of +0.000576 to +0.004793, Hit@1 of +0.000895 to +0.009490, and Recall@10 of −0.000211 to +0.002266. The corresponding entry-count intervals were approximately +2 to +50 actives and −114 to −18 measured weak entries. Removing the three largest positive target contributions left 11 extra active entries. These intervals condition on the fitted scores and selection, so they omit uncertainty from the search and retraining.

### Joint Prediction

The same rule refined six established policies across eight library compositions. The table uses the highest historical pooled MAP@10 among the non-shuffled policies **within each composition**. It then applies the review to that exact policy. This is a retrospective comparison. It gives no prediction-time oracle for choosing a policy.

| Library composition | Previous policy | Previous MAP | Reviewed MAP | Δ first hits | Δ actives | Δ weak |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Whole fold | Balanced display | 0.791518 | 0.791596 | 0 | +1 | −113 |
| Random 96 | Adaptive direct | 0.759024 | 0.759473 | +12 | +13 | −36 |
| Library 96 | Balanced direct | 0.770285 | 0.770517 | +3 | +10 | −97 |
| Mixed 96 | Balanced direct | 0.763768 | 0.764568 | +26 | +1 | −84 |
| Mixed 360 | Adaptive display | 0.768829 | 0.769084 | +6 | +8 | −16 |
| Library 360 | Balanced display | 0.773691 | 0.773897 | +3 | +10 | −127 |
| Random 360 | Adaptive direct | 0.765537 | 0.765845 | +7 | +9 | −22 |
| Random 1,350 | Balanced display | 0.782204 | 0.782410 | +3 | +4 | −151 |

Each of the 48 matched comparisons recovered more actives, returned fewer measured weak entries and improved MAP. Recall improved in 47 and fell by about 0.000006 in the mixed 96 balanced direct comparison. First-place hits rose in 39 and were unchanged in nine. Measured preference improved in just 26. The library settings reuse the same queries. Treat them as sensitivity checks.

The established balanced extended route also improved, from 0.791332 to 0.791442, with four more active entries and 87 fewer weak entries. Against the stronger whole-fold balanced display route, the later-cohort MAP change had a descriptive group interval of −0.000092 to +0.000295. Weak entries fell by 113 with an interval of −214 to −40. Unknown entries rose by 112. Active recovery at ranks 6–10 dropped by 12 while ranks 1–5 gained 13. The whole-fold article subgroup lost 0.000280 MAP. The adaptive extended route retained fewer weak entries overall at a cost in MAP and measured preference.

**Neighbour control.** Holding the original neighbour weights fixed, replace the donor identities with eligible random peers from the same library. In the whole-fold balanced display comparison, all 24 random draws lost active entries, averaging about 16 fewer than the original order. Omitting donor support lost 13. Actual neighbours yielded one extra. This suggests that relevant neighbours help avoid damage during exclusion. A learned selector between the two extended policies reached only 0.790650 in the whole-fold setting and was not adopted.

## How the review works

1. Stage 4 builds a candidate panel for each molecular bank. It includes 22 leading prior contenders and 26 molecular nominees. Per-fold training uses candidate features made with the relevant groups excluded. Missing full-bank evidence receives an explicit availability flag and a fallback. The models use historical evidence only at inference.
2. The full-bank set model adjusts log rank in the existing ten. A blend of molecular attention and a pairwise comparison proposes an alternative leader. Independent Prediction requires positive corroboration from the full bank. Joint Prediction keeps the established order as its starting point. It requires stronger corroboration and a highest peer similarity below 0.54 to allow this promotion.
3. Candidate scores combine recovery models, active and observed-response estimates, selectivity and agreement across banks. The pairwise heads compare each candidate against three common references using an antisymmetric margin. The first-place head uses positions 1, 2 and 4. The lower-rank head uses positions 5, 9 and 13. Measured-only response learning is separate from recorded-activity ranking.
4. For Independent Prediction, three of four component groups must prefer the challenger and the adjusted advantage must exceed 0.75. A small weakness penalty reduced measured weak entries by a further 11 at a cost of one active relative to omitting that penalty. Joint Prediction uses up to 16 same-library peers, protects targets on which both orders agree, and requires a lower predicted weak margin. The second replacement is permitted only if the first passes.
5. Both reviews protect the first five positions of their updated order and admit at most two challengers. Each returned protein keeps its own identity, entry score and priority. The implementation is in [refinement.py](../src/aigis/phase17/refinement.py), [panel_models.py](../src/aigis/phase17/panel_models.py) and [panel_review.py](../src/aigis/phase17/panel_review.py).

## Verification and interpretation

The public calculation reproduced all 8,978,760 ordered positions from saved scores across one independent and 48 joint comparisons. The separate admission-only replay also matched its expected digest. Reloading the fitted candidate models and rescoring all four folds on an NVIDIA L40S reproduced all 183,240 Independent Prediction positions. The largest absolute difference across the nine intermediate score arrays was below 0.000002.

CPU rescoring changed 25 of 183,240 positions across 13 queries. All reported recovery, rank and measured-preference metrics were unchanged. Hardware-sensitive near ties make stored scores and output digests important. These checks start from stored candidate features or scores. They do not reproduce the original training process.

### What survived refitting

The sensitivity study trained 28 neural configurations across four folds, with 112 fold checkpoints. It covered two molecular banks, four model families and three seeds, plus two matched seeds per bank without the set model's relation channels. All six new fits of the two strongest stand-alone rerankers fell below the adapted reference. Averaging the two matched full-bank set fits scored 0.751492 with relation channels and 0.751552 without. There is no evidence here for a gain attributable to those channels.

**Independent Prediction.** We changed four neural components together, covering the full-bank set model and adapted attention, coverage and lower-rank recovery. We independently changed the fitted fusion and pairwise trees. Other historical components stayed fixed. Crossing three new neural fits with three new sets of trees gives nine comparisons on the same molecules.

| Fixed rule after refitting | Pooled MAP@10 range | Δ first hits | Δ active entries | Δ weak entries |
| --- | ---: | ---: | ---: | ---: |
| Preserve the original top five and review ranks 6–10 | 0.751932–0.752063 | 0 | +4 to +27 | −53 to −40 |
| Rerank and review | 0.751312–0.751790 | −19 to −5 | +5 to +25 | −52 to −40 |

All nine admission-only comparisons improved active recovery and excluded more measured weak entries. In all nine, enabling reranking lowered MAP below the adapted reference. Keeping the original neural weights and changing only the learned trees yielded 0.753699–0.753745 with reranking. This localises the sensitivity to the neural fits as a group. Use admission alone as the starting point for future refits. Preserve the complete fitted order for independent confirmation.

**Joint Prediction.** We paired the three new neural and tree fits and applied the same policy to the strongest previous order in each of the eight compositions above. These 24 comparisons share the queries and components. The effect depends on the library.

| Composition | Higher MAP | More first hits | More active entries | Fewer weak entries |
| --- | ---: | ---: | ---: | ---: |
| Seven smaller library settings | 20 of 21 | 21 of 21 | 18 of 21 | 21 of 21 |
| Whole fold | 0 of 3 | 1 of 3 | 0 of 3 | 3 of 3 |

For example, random libraries of 96 gained 8–17 active entries and excluded 34–37 additional measured weak entries across the three refits. In mixed libraries of 96, MAP improved in all three refits but active counts changed by +4, −1 and +4. In the whole fold, the refits lost 9–15 active entries and excluded 98–129 more measured weak entries. Requiring the challenger to have strictly greater peer support reduced the loss to 5–9 actives. Preserving the first five alone also failed to remove that loss.

The clearest leads for further testing are lower-rank admission in Independent Prediction and the review of smaller libraries in Joint Prediction. Retain the established whole-fold policy. Library composition, density and size change together here, so these comparisons cannot establish a causal size threshold. Reserve an independent test of both modes with the scoring rules and library definitions frozen in advance.
