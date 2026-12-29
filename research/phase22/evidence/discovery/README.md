# Discovery across the reviewed human catalogue

**The selected unfamiliar-only list retrieved 109 of 2,748 measured actives, against 82 for the historical calendar model.** The corresponding weak returns fell from 46 to 34 among 1,872 measured weak associations. These are top-ten lists restricted to proteins without approved historical measurements in each year. They are diagnostic lists. A test requiring an unfamiliar candidate to replace a familiar candidate exposed substantial opportunity costs.

## Study population

The catalogue contains 20,429 reviewed accessions. For each query year the risk set excludes every receptor considered familiar under the historical reporting rule. Models score the entire remaining risk set. The study uses 60,751 molecules from 2021–23 and 71,170 recorded associations. Of these, 4,626 records lie on the unfamiliar side, including six with neither clear sign. Seventy-four unfamiliar proteins had at least one measured active. The 48,022 molecules with an active label enter MAP@10. The known-receptor list starts at .563691 with 34,503 active and 9,485 weak associations returned. Those counts cover all queries.

The separate training clocks span 2017–19. Three natural periods provide 6,956 observations. Twelve additional omissions simulate unfamiliar families on 73,348 observations, with repeated use across omissions. Calibration uses 2020. The later years are development data. Modern sequence, language-model, structural and annotation features make this a retrospective experiment. The split does not estimate prospective deployment performance.

## What the models learned

The shared model distinguishes a source reporting any result, reporting an active, and the sign of a measured interaction. In training, each report competes against 64 draws from the unfamiliar universe, with its known sampling probability used to correct the choice logits. Unmeasured alternatives train report selection only. The receptor side includes domain, function, biological process, sequence words, protein language-model representations, regions and cavities. Twelve configurations each use three seeds.

The conditional arm removes the baseline receptor intercept. The coverage arm increases the weight given to low-exposure examples. Both arms still use protein information. A frequency discount uses only the 2020 forecasts and penalises candidates repeatedly proposed at or above a given rank. After fusing the two adjusted lists with equal weights, the selected policy combines that ranking with the earlier pseudo-calendar predictions, also at equal weights. The study explored multiple policy families and temperatures. The winner was selected on the later development panels.

| Unfamiliar-only policy | At ten, active | Weak | Targets hit | Families hit | Actives after dropping the best target |
|---|---:|---:|---:|---:|---:|
| Historical pseudo-calendar | 82 | 46 | 12 | 9 | 60 |
| Exposure-weighted ranking, excess rule | 104 | 17 | 4 | 4 | 21 |
| Two adjusted lists | 103 | 14 | 4 | 4 | 52 |
| Two lists plus historical nominations | **109** | 34 | 11 | 9 | 74 |

The last row gained 37 associations and lost ten. Recovery rose from 2.98% to 3.97%. The paired family-grouped change was +0.98 percentage points [−0.98, +2.95]. Two families gained and three lost. The year counts were 61/36/12 compared with 61/6/15. The gain depends heavily on 2022 and the unfavourable leave-one-family estimate crosses zero. A static rule found 390 actives at 32, including 375 from one target. These patterns call for reporting receptor-level coverage and concentration alongside pooled counts.

## Cost in the original ten

On the familiarity-adjustment sweep, forcing a replacement of the last position on every query displaced 386 active associations. The strongest eligible forced variant in that sweep recovered only 26. Calibrated gates sometimes made no harmful changes, but none recovered a measured unfamiliar active. Retain a separate discovery output while investigating selective admission. This conclusion applies to the tested policies and the historical known list.

## Numerical record

- The [all-risk forecasts](competition/nomination.tsv), [shared-budget comparison](competition/competition.tsv) and [paired contrasts](competition/contrasts.tsv) cover initial policies and earlier channels.
- The [familiarity-adjusted ranks](familiarity/ranks.tsv), [subgroups](familiarity/groups.tsv), [paired effects](familiarity/effects.tsv) and [displacement costs](familiarity/trade.tsv) retain all settings above. The selected row is `half / duet / normalised`. The uncertainty calculation clusters the signed changes by family, receptor or chemical group and conditions on the fixed fits and lists.
- The original input and output digests accompany both sets of aggregate tables. No per-compound memberships or label files are distributed.

## Admission under competition

See the [annual neighbourhood and exchange study](ADMISSION.md) for the direct test of when an unfamiliar protein can enter a ten-target list.

## Molecular series

The [reciprocal-neighbour study](series/README.md) improves restricted top-ten recovery from 121 to 125 active pairs. It reaches the same 11 receptors and nine families, with no persuasive improvement in open-list admission.

## Forward calibration

[Forecast 2022 and 2023 from earlier development years](forward/README.md) using chemical and receptor exclusions. Separate the first unfamiliar candidate, the full research list and the effect of displacing established targets.
