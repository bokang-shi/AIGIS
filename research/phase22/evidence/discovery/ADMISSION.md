# Annual nomination and full-catalogue competition

The [previous two-stage study](README.md) found 109 of 2,748 active associations at ten among unfamiliar receptors alone. A new policy uses each annual cohort as an unlabelled Joint Prediction library. It raises that count to 121. The full-catalogue policy below has a different job. It must also decide when a new candidate is worth a slot otherwise occupied by an established target.

## Unfamiliar proteins only

| Nomination at ten | Actives | Weak | Receptors with an active hit | 2021 / 2022 / 2023 |
|---|---:|---:|---:|---|
| Prior pseudo-calendar | 82 | 46 | 12 | 61 / 6 / 15 |
| Earlier mixture | 109 | 34 | 11 | 61 / 36 / 12 |
| Random annual peers | 92 | 27 | 11 | 32 / 49 / 11 |
| Batches of roughly 96 | 86 | 29 | 9 | 30 / 44 / 12 |
| Full annual neighbourhood | **121** | 51 | 11 | 63 / 40 / 18 |

The annual method uses twelve neighbours in a projected space of historical ligand scores. A candidate receives credit for neighbour support above its average frequency. Its active recovery rises from 2.98% to 4.40% against the pseudo-calendar, a gain of 1.42 percentage points, family interval [−.71, +3.55]. Removing the most successful receptor leaves 82 recovered associations for the new policy, versus 60 for the earlier reference when its own best receptor is excluded. These scores use unusually large libraries and modern retrospective biological inputs.

## Competition with established targets

| Full top-ten policy | Switches | New active | Active displaced | Active balance | Weak balance | MAP@10 |
|---|---:|---:|---:|---:|---:|---:|
| No exchange | 0 | 0 | 0 | 0 | 0 | .563691 |
| Consensus, always replace last | 60,751 | 27 | 386 | −359 | −155 | .562933 |
| Consensus, biological support and price | 10,521 | 23 | 9 | +14 | −3 | .563701 |
| Corroborated, stricter gate | 7,016 | 23 | 2 | **+21** | −3 | .563717 |
| Same rule with donors reassigned | 777 | 0 | 0 | 0 | −1 | .563691 |
| Same rule with queries reassigned | 948 | 0 | 0 | 0 | −1 | .563691 |

Every row protects at least the first five slots. The stricter gate requires a regional support advantage over a decoy, agreement among biological channels and a low estimated active yield for the displaced target. It returns 34,524 actives and 9,482 measured weak associations overall. MAP uses the 48,022 molecules with a recorded active. Counts use all 60,751. The MAP change is +.0000256 [−.0000305, +.0000817]. Only two target families account for the 23 gains, including 22 in 2021. An accepted unfamiliar target can be unmeasured. The 7,016 switches cannot be interpreted as verified hits or errors. The two reassignment controls accept fewer candidates than the original rule. They test the entire decision under perturbation, including its propensity to switch.

These are selected development rules. The first scan combines 33 rankings with 52 admission policies. The second compares 44 nominations and 32 exchange rules under three assignments. It reproduces the previous consensus result before recording its own summary. The new mechanism demonstrates limited successful displacement. It does not establish useful performance on completely unsupported proteins across the proteome.

[First nominations](admitA/ranks.tsv) · [Unfamiliar recovery effects](admitA/effects.tsv) · [First competition](admitA/exchange.tsv) · [Second nominations](admitB/unfamiliar.tsv) · [Second contrasts](admitB/paired.tsv) · [Second competition](admitB/admit.tsv) · [Implementation](../../studies/transfer/) · [Run arguments](../../studies/transfer/transfer.json)

## Equal budgets and sources of the improvement

A follow-up fixes the number of replacements by year at the values implied by the original support rule. The comparison uses the same pool of 39,776 affordable positions and records reassigned scores **before** reading outcomes. In the smaller-budget rows we take the 2,000 best supported positions pooled across years. The reported budget is a selected development result.

| Allocation | Switches | New active | Active displaced | Active balance | Weak balance |
|---|---:|---:|---:|---:|---:|
| Actual, threshold by year | 7,016 | 23 | 2 | +21 | −3 |
| Donors reassigned | 7,016 | 0 | 21 | −21 | −2 |
| Queries reassigned | 7,016 | 8 | 8 | 0 | −4 |
| Actual, support first | 2,000 | 23 | 0 | **+23** | 0 |
| Donors reassigned | 2,000 | 0 | 3 | −3 | −2 |
| Queries reassigned | 2,000 | 4 | 0 | +4 | 0 |

The 2,000-switch rule adds one measured weak return and removes one. Its MAP@10 reaches .563721, a change of +.0000297 with interval [−.0000261, +.0000855]. The rule recovers 22 associations from one family in 2021 and one association from another family in 2023. It offers a useful example of selective admission under full competition.

We then reallocated the original 7,016 decisions at random within increasingly fine strata. Conditioning only on year gives an expected **−13.79** net actives and a central 95% simulation range [−22, −6]. None of 16,384 draws reaches +21. Holding the proposed target fixed within year raises the expectation to **+19.65** and 915 draws reach +21. Also fixing a price band gives **+20.07**, with 2,992 draws reaching +21. These last two controls freeze 2,720 and 3,985 decisions respectively. The main advantage appears to be selecting specific successful receptors. Evidence of additional molecule-level precision within each receptor is limited. The simulation measures conditional allocation, with no correction for policy selection.

[Matched exchanges](matchedB/prices.tsv) · [Conditional allocation](matchedB/conditional.tsv) · [Receipt](matchedB/receipt.json) · [Policy code](../../studies/transfer/capacity22.py)
