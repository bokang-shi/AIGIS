# Measured returns at three and ten targets

This development analysis uses the same 21,856 queries, 18,164 positive queries and fixed 2,117-target universe as the [screening comparison](../README.md). All 36 options are post-selected. A reported weak interaction and an unmeasured interaction are distinct outcomes. No reserve was opened and no fitted model was changed.

## Separate ordering from admission

First keep the ten targets and change the early order. Then hold the top three in exact order while allowing more conservative admissions to the last seven places. Both invariants are checked on every list. Counts are measured query–target occurrences across all queries. MAP uses positive queries.

| Mode and change | MAP@10 | Δ active at three | Δ weak at three | Δ active at ten | Δ weak at ten |
|---|---:|---:|---:|---:|---:|
| Independent maximum | .78016519 | — | — | — | — |
| First change from maximum | .78008997 | −15 | −121 | 0 | 0 |
| Second change from first | .78003729 | 0 | 0 | −7 | −53 |
| Joint maximum | .82528576 | — | — | — | — |
| First change from maximum | .82512128 | −28 | −236 | 0 | 0 |
| Second change from first | .82510988 | 0 | 0 | −1 | −62 |

Changing the order moves weak counts at three by −121 [−193.5, −48.5] and −236 [−430.6, −41.4]. Changes in active counts are −15 [−30.3, +0.3] and −28 [−60.8, +4.8]. The corresponding counts of unmeasured returns rise by 136 and 264. They do not establish superior unmeasured activity.

The second change affects 1,956 Independent and 664 Joint lists at ten. The Joint changes remove 9 actives, 78 weak and 578 unmeasured occurrences and add 8, 16 and 641. The net change is −1 active [−10.4, +8.4] and −62 weak [−172.2, +48.2]. The effect on MAP is −.0000114 [−.0000684, +.0000456]. Both admission comparisons remain uncertain.

## Compare both changes against Phase XX

| Mode | Active at ten, change | Weak at ten, change | MAP@10 change |
|---|---:|---:|---:|
| Independent | +64 [−10.5, +138.5] | −154 [−234.4, −73.6] | +.008599 [−.000416, +.017613] |
| Joint | +218 [−129.0, +565.0] | −317 [−590.9, −43.1] | +.013795 [−.004692, +.032282] |

All intervals are nominal paired 95% sandwich intervals clustered by the original chemical group. There are 3,679 groups for counts and 3,407 for MAP. They condition on the chosen rules, exclude search uncertainty and assume no additional dependence across groups. Joint Prediction uses a common library. Replication on new libraries is essential. The narrowest defensible observation concerns exposure to measured weak interactions. The data do not establish a lossless replacement.

## Exact trade-offs among the available options

For a sensitivity calculation only, assign one unit to an active result, zero to an unmeasured result and a cost of λ to a measured weak result. For each mode and depth independently, maximise A − λW. [The frontier](frontier.tsv) enumerates count pairs that no other tested rule improves in both dimensions, with at least one strict improvement. The bounds give the exact nonnegative λ interval for which each point maximises that expression. Equality is a tie. Costs have no calibrated physical or monetary meaning.

- At depth three the Independent choice switches at 15/121. Joint has an intermediate point with 18,556 active and 5,614 weak returns. It is optimal between 2/19 and 8/61.
- At ten the maximum-activity set gives way to cautious admission at 7/53 for Independent and 1/62 for Joint. These ratios describe observed totals. They are unstable when differences are small.
- At a penalty of one quarter the first change has a net advantage of 15.25 [−7.97, 38.47] for Independent and 31 [−26.19, 88.19] for Joint. The choice depends on the screen. Do not use λ to choose a production model on these observations.

## Reproduction

[Operating points](operating_points.tsv) · [Membership changes](changes.tsv) · [All 120 contrasts](contrasts.tsv) · [Receipt](verified.json) · [Program](../../../../studies/biology/compare_cost22.py)

Set `AIGIS_ACTIVE` to the repository root, `AIGIS_PRIVATE` to the authorised development runtime and `RANKING22_OUTPUT` to the Phase XXII ranking directory with the locked `early/choicesA` packet. Use Python 3.11 with NumPy and SciPy. The program checks the original reader, label bank, issue and all prediction digests. It writes only to a new destination. The counts, breakpoints and contrasts are aggregate outputs. Labels and orders remain private.

```sh
python -B research/phase22/studies/biology/compare_cost22.py comparison-new
```
