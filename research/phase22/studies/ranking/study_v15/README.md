# Exact selection with co-active targets

When more than one receptor is active, average precision depends on which active receptors appear together. With the same fixed membership and leader, explicitly estimating these interactions improved the point-only objective on both later development arms. That mechanism alone remained behind the stronger learned v14 ordering. When regularized toward v14, it produced a much smaller incremental gain with confidence intervals spanning zero.

## What the solver optimizes

Let Yᵢ be the indicator of an observed active and M the number of observed actives among **all eligible targets** for a query, including those outside the ten returned positions. Use one for M if there is no observed active. In a fixed ordered list, the expected AP contribution at rank r is

    ( E[Yᵢ/M] + Σⱼ E[Yᵢ Yⱼ/M] ) / r

where i occupies rank r and j ranges over earlier positions. Each co-active pair contributes once, at its later position. The fitted singleton head estimates the first moment. For every active i on a training slate, a second learner predicts whether each other nominee j is active, weighting by inverse M and the earlier chemical-group weight. Multiplying this conditional prediction by the singleton moment estimates the co-active term. Geometric pooling of the two directions makes it symmetric. Individual edges cannot exceed either singleton moment. The optional bounded variant also caps total incident edge mass at the nonnegative difference between estimated active probability and singleton mass.

For a given subset of chosen candidates, the incremental reward of appending a candidate depends only on the subset and occupied slots. The dynamic program uses this property to find the highest-scoring list. Prefix protection, per-position movement friction, admission fees and expected measured-weak costs enter explicitly. The solver considers up to four additional targets chosen by a frozen active-minus-risk score. The first position is always fixed.

Exactness applies to the specified surrogate on its finite menu. Estimation error, nomination limits and frozen slots remain. Of 18,323 eligible later queries, 6,879 Independent and 7,467 Joint examples had all incumbent entries represented among the 32 scored candidates. Other entries were fixed in place and excluded from utility terms. The `complete` and `incomplete` rows in the comparison table isolate these settings.

## Test of the mechanism

| Reordering v14, no candidate addition, first rank protected | Point-only original MAP | With coactivity | ΔMAP on 14,631 positive later queries | ΔMAP on 2,278 multi-active later queries |
|---|---:|---:|---:|---:|
| Independent | .777126 | .777799 | +.000837 [.000290, .001383] | +.005536 [.002672, .008400] |
| Joint | .822475 | .822973 | +.000618 [.000070, .001167] | +.003774 [.000874, .006674] |

This is the `v14_point_1_0_0_0_0` to `v14_real_1_0_0_0_0` comparison. It holds the eligible observations, singleton forecasts, leader, membership and zero movement cost fixed. Intervals use paired chemical-group t estimates. The corresponding fitted coactivity scores also exceeded the product approximation by .000668 in Independent Prediction and .000316 in Joint Prediction on the later cohort. Relational identity remains uncertain. The estimated gain over support-matched receptor reassignment was +.000089 [−.000246, +.000423] and −.000088 [−.000462, +.000285], respectively. These are refits of the conditional learner with the same upstream inputs. They cannot quantify the full biological contribution.

## Exploratory retained operating points

| Arm and chosen policy | Original MAP@10 | Later ΔMAP over corresponding v14, paired 95% bootstrap interval | Active / weak change at three versus v12 | At ten versus v12 | Mixed preference change versus v12 |
|---|---:|---:|---:|---:|---:|
| Independent `v14_real_1_2_160_0_3` | .779912 | +.000064 [−.000034, +.000218] | +13 / +82 | +6 / −35 | −.000726 |
| Joint `v14_real_3_2_45_0_3` | .824989 | +.000024 [−.000008, +.000071] | +39 / +70 | +8 / +3 | −.000395 |
| Independent `balanced_real_1_2_160_0_3` | .779679 | +.000128 [−.000041, +.000343] | +10 / −18 | +7 / −14 | +.000415 |
| Joint `balanced_real_3_2_45_0_3` | .824647 | +.000044 [−.000033, +.000139] | +3 / −2 | +8 / −5 | +.000172 |

The two balanced rows start from v14's balanced alternatives. The suffix gives the count of protected leading positions, extra candidates, movement friction, weak charge and admission fee. The last three are multiplied by 1,000 for naming. The paired bootstrap used 4,096 chemical-group draws on the later cohort. The original MAP calculation keeps all earlier and protected queries unchanged and adds the later AP sum change divided by 18,164 original positive queries. The eligible later cohort includes 6,119 mixed queries for preference. Censored preference averages active–weak ordering accuracy within a molecule and then over molecules. Two omitted targets receive half credit. Repeated strategy selection makes the intervals descriptive.

## Reproducibility

Run `python study_v15/verify.py` in the ranking directory with the preceding source bundles present. The scalar reference in `source/portable/ap_order22.py` checks 40,312 legal assignments without scientific dependencies. The compiled solver was checked against 6,524 enumerated assignments and 100 direct AP calculations during the scheduled study. The released data include all 32 fitted-model receipts and 484 named list policies, including duplicate orders, losses and rejected trade-offs. Bootstrap intervals appear only for the indicated comparisons. NA means unavailable or inapplicable.

The research path is `ap_conditional22.py`, followed by `ap_policy22.py` and `ap_subset22.cpp`. The prior and new order issuers are `reissued14_22.py` and `reissued15_22.py`. Replaying sourced predictions requires the authorized private inputs and fitted models. No reserved outcome was used, and no production asset was changed.
