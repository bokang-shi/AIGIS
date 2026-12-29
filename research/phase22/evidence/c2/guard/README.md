# C2 · Agreement helps report recovery, while a breadth gate misses useful cases

This follow-up reuses the 15 profile fits on the common D archive. The same primary and sensitivity results remain in the original assessment. This analysis was designed after those outcomes had been inspected. The 100 approved drugs have 1,051 known reports and span 85 scaffold groups. Training used the historical 8,336-target axis. These data do not measure current reviewed-human inference.

## The question

Ordinary and conditioned profile rules improved total reports on the clean 100 but hurt first ranks on the 13,824 development molecules. Could requiring agreement confine changes to molecules with multiple reported targets? Four chemical breadth heads vote. Three positive votes make a query eligible. The **guarded** rule then requires two target heads to agree on first-position movement and on each tail replacement. The shuffled control used as a voter shuffles the auxiliary exposed report context within a reporting count. Both the class label and direct conditioning class remain intact.

| Rule | First hit / 100 | Any hit / 100 | Reports in ten | Mean recall | MAP at ten |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPB3, seven refits | 51 | 82 | 234 | .47255 | .31849 |
| Phase XVII, development selection | 49 | 82 | 244 | .48844 | .33014 |
| Phase XX | 51 | 81 | 245 | .49177 | .33385 |
| Original breadth ordering | 53 | 82 | 244 | .48844 | .33361 |
| Original ordinary admission | 53 | 82 | 254 | .50856 | .33392 |
| Guarded agreement, primary here | 50 | 82 | 248 | .49033 | .32748 |
| Agreement without breadth gate | 51 | 82 | 253 | .50425 | .33133 |

The primary changes only six leaders and 18 slots of membership across 13 lists. It gains four net reports over Phase XVII, all among the 42 broad profiles. Compared with PPB3 the first-hit difference is −1 point [−6.93, +4.90] and the report difference is +14 [0.00, 29.53]. None of the new rules breaks the 82-drug coverage tie. The same 82 can mask differences in which drugs are retrieved.

**The useful mechanism is agreement on which targets to add.** Removing the breadth gate changes membership in 59 lists, with 83 replacements. This retains 253 of the 254 total reports achieved by ordinary admission, which used 147 replacements. The identities need not agree. Relative to Phase XVII, the ungated rule gains 19 reports and loses ten, a net +9 [2.65, 16.84]. Against PPB3, the difference is +19 [6.25, 33.33]. The first-rank tie with PPB3 comprises four gains and four losses. All intervals use 6,000 paired scaffold draws and condition on existing fits. They do not correct for earlier exploration on the same labels.

## Why the gate does not transfer

Among 13,824 development molecules, 692 had at least five reports. The gate selects 2,235 and captures 450 of the 692 (65%). On the 100 approved drugs, it selects 20 and captures 14 of the 42 broad profiles (33%). The gate enriches broad examples in both panels. Its misses are more consequential on the approved drugs. Even 22 of the 66 drugs with zero positive votes have broad reporting histories.

On development, guarded agreement saves most of the first-rank losses of ordinary admission but still costs 49 first hits and 14 reports relative to Phase XVII. Among the 692 broad development cases it gains seven first hits. Ungated agreement loses 340 first hits overall. The existing selection rule chooses Phase XVII. Keep the ungated action as a candidate for tail recovery on a fresh cohort. Do not promote a broad-profile claim from the retrospectively observed 42 drugs.

## Tables

`DESIGN.md` specifies the rules and protected positions. `changes.tsv` records eligibility and interventions before outcomes. `selection.tsv` and `development.tsv` show the development screen. `metrics.tsv`, `paired.tsv` and `strata.tsv` contain the clean 100 results. `diagnosis.tsv` was calculated after grading and shows the profile shift. `manifest.json` records all source and decision digests needed to identify the corresponding study. No subject rows or model assets are included.
