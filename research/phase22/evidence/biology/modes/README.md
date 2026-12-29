# Where does Joint Prediction gain on Independent Prediction?

The [selected strategies](../screening/README.md) use exactly the same original 21,856 queries. MAP averages over 18,164 positive queries in 3,407 chemical groups. Across these queries, Joint Prediction gains .045121 MAP@10 [.027934, .062308]. The difference between that gain and the Phase XX Joint advantage is +.005244 [−.004830, .015317]. Comparing the strategies gives clearer evidence than comparing successive versions.

| Positive subset | n | Independent | Joint | Δ MAP@10 and nominal 95% interval | Net active | Net weak |
|---|---:|---:|---:|---:|---:|---:|
| Full comparison | 18,164 | .78017 | .82529 | +.04512 [.02793, .06231] | +674 | +494 |
| Later, similarity below .50 | 6,688 | .68875 | .79729 | +.10854 [.07035, .14674] | +602 | +474 |
| Later, .50 to below .70 | 5,700 | .83747 | .85254 | +.01507 [.00913, .02100] | +64 | +17 |
| Later, .70 or higher | 2,244 | .87425 | .87518 | +.00093 [−.00513, .00699] | +5 | +4 |
| Both measured signs | 6,481 | .78725 | .87045 | +.08320 [.03901, .12738] | +404 | +344 |
| Two to four active | 2,929 | .71191 | .75202 | +.04012 [.00869, .07155] | +269 | +36 |
| At least five active | 147 | .66138 | .67793 | +.01655 [−.00097, .03408] | +6 | −1 |

Counts sum over all queries in each scope, including those without positives. The three similarity bands are the inherited development field for the later roster only. They contain 14,632 positives and retain the original roster's protected identity. The alternate calculations on 18,323 eligible later inputs elsewhere exclude that row. Do not combine the denominators. The other subsets overlap.

## What the lists share

An observed active at position j contributes the fraction of its first j returns that are active, divided by the query's entire measured active count. Classify its credit as shared if the same target occurs in both top-K lists. Subtract the Independent credit from Joint credit in each class. Together the two components reproduce the AP difference for every query and depth. At ten the common targets account for +.024437 [.015764, .033111]. Targets in only one list account for +.020683 [.009688, .031679]. The first quantity includes changes to preceding hits as well as the target's rank. These are accounting components. A causal estimate of the ordering stage would need fixed nominations.

Of the positive queries, 2,053 improve, 656 decline and the rest tie within 1e−10. Giving each chemical group equal weight reduces the difference to +.00775. Dropping the three groups with largest total improvements leaves +.03224. For the lower-similarity subgroup these values are +.05007 and +.07772. No effect here has a correction for policy selection. The intervals use the same group sandwich estimate and Student quantile as the [direct replay](../replay/README.md).

## Additional recovery and its cost

Each list has ten places. On average 7.66 targets overlap. Joint uniquely returns 777 measured actives and 902 weak pairs. Independent uniquely returns 103 actives and 408 weak. Net active gains are accompanied by additional measured weak entries. A hypothetical value of +1 per net active and −0.5 per net weak gives +427 [63, 791] over all submissions. With equal absolute values this becomes +180 [−336, 696]. These examples assign no value to unmeasured pairs. They are sensitivity analyses, not a utility function inferred for a laboratory.

Even with perfect post hoc ordering, taking the union of the two top tens and retaining at most ten improves the Joint ceiling only from .89532 to .89951. Adding upstream nominations offers a larger opportunity. See the [staged ceilings](../ceiling/README.md) for their own candidate sets and starting forecasts.

## Reproduction

The [calculation](../../../studies/biology/mode_difference22.py) checks the immutable screening packet and reuses only the approved development bank. After restoring the earlier private inputs, set AIGIS_PRIVATE to the runtime root and run `python research/phase22/studies/biology/mode_difference22.py newname`. Use an unused alphanumeric output name. The only public inputs needed for the [figure](../../../manuscript/figures/modes/README.md) are these three tables and their [hash receipt](verified.json).

[Five policy pairs at K of 1 through 10](components.tsv) · [Grouped comparisons](paired.tsv) · [Cost sensitivity](cost.tsv)
