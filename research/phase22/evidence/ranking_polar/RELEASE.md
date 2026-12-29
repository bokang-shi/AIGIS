# Local polar chemistry recovers a difficult galectin series

**Phase XXII development study, 29 December 2026.** A local chemical contrast recovers 61 additional active leaders within a single 80-molecule group. The effect survives removal of shared generic scaffolds. It depends on the historical assay mix. The case supports studying chemical context and assay provenance together. A general selectivity advantage remains unproven.

## Original development benchmark

The [frontier](frontier.tsv) contains all 21,856 queries. MAP@10 averages the 18,164 with one or more active targets. The active and measured-weak leader counts use the full roster. Across 6,481 mixed molecules, concordance compares each active with each measured weak target, ties pairs absent from the top ten and averages each molecule once. The intervention preserves all ten targets in each list. The historical development gate allowed 18,323 later molecules to change. One excluded row and the 3,532 earlier outputs are untouched.

| Incoming order | MAP@10 before | MAP@10 after | Additional active leaders | Change in weak leaders | Concordance after |
|---|---:|---:|---:|---:|---:|
| Balanced Independent | .776780 | .778354 | +60 | −61 | .869799 |
| Independent with historical counts | .776922 | .778496 | +60 | −61 | .869916 |
| Balanced Joint | .822068 | .823417 | +49 | −59 | .903503 |
| Joint with the historical survey rule | .822220 | .823596 | +50 | −59 | .903503 |

Against the archived Phase XX Independent and Joint starts, the count-based Independent and survey-based Joint orders improve MAP@10 by .007057 and .012281 respectively. Prior changes to membership at ten belong to earlier operators. The count-based order excludes the shuffled negative control from the numerical headline.

The balanced Independent change is +.001574 with a chemical-group 95% interval of [−.001743, +.004890]. The Joint change is +.001349 [−.001991, +.004688]. These are paired fixed-rule estimates before accounting for development selection. The [screen](screen.tsv) shows all 47 identity-disjoint and 42 scaffold-excluded proposals on four inputs. The named rule was selected after error analysis on this development cohort. The largest gains come from a single group in role 2. Excluding it leaves −.000106 Independent and −.000332 Joint. The [group ledger](groups.tsv) records every changed group. The study does not establish transfer to an unseen receptor family.

## What the operator sees

The private model contains 55,307 historical preference contrasts on 334 receptor pairs, from 30,390 distinct historical molecules. Each training ligand was active at one protein and measured weak at the other. Neither historical target names nor development group identifiers enter the score. The pair selects a historical panel. Training excludes registered aliases and exact Bemis–Murcko frameworks shared with the submitted cohorts.

For an incoming pair we require at least 45 historical contrasts and at least ten in each direction. The smaller historical class must be the nominated runner-up. Absolute smoothed imbalance must lie strictly between .05 and .86. Anonymous polar environments and ring substituents are compared at multiplicity thresholds of one, two, three and five. Class prevalence, consistency after downweighting large scaffolds and motif frequency weight each environment. A Tanimoto similarity is averaged within each historical class. The challenger must lead by more than .20 on the weighted difference, combining 70% polar environments and 30% ring context. The nearest historical polar-count similarity must reach .38. The only action is a top-two swap.

The [portable implementation](../../studies/ranking/study_v10/source/portable/polar22.py) enumerates all qualified historical pairs independently of the current application. It reproduced every archived order on all four inputs from raw SMILES, including reversed subsets and explicit veto checks. The [replay receipt](replay.tsv) records hashes of 73,292 ordered lists. This certifies the new decision given its inputs. It does not certify raw reconstruction of each earlier ranking stage.

## Why the case matters

A difficult series switches preference from P17931 to P09382. In the historical panel, 46 ligands supported P09382 and 135 supported P17931, across 41 scaffolds. Every contrast used the same ligand, document, endpoint and source at both targets. Both numerical responses were available in 180 of 181 contrasts. Median pX differences for P09382 minus P17931 were +1.225 and −1.420 in the two directions.

Removing even shared generic skeletons retains .778340 Independent and .823582 Joint. Requiring matched ligand, paper, endpoint and source retains .778345 and .823307. Conventional stereo Morgan, feature Morgan, atom-pair and torsion centroids fail to recover this group under the same coverage mask. The secondary ring-surface representation recovers much of it. The [sensitivity table](sensitivity.tsv) includes descriptor, transfer and chronological restrictions. Its `corrected` field is the contribution of group 78 to overall MAP change and `outside` is the change among all other positive queries.

The [historical evidence](historical.tsv) shows a strong confound. All 46 preferences for P09382 were reported by two papers in 2021 and in one endpoint category. The opposite class contains 131 of 135 measurements in the other category, including 122 from 2023. With a 2022 cutoff the original majority direction reverses, so this challenge is unavailable. Requiring both responses to be numeric everywhere also removes the overall gain through newly affected groups. This case can reflect a paper or endpoint signature shared with a chemical series.

Across 99 unrestricted shuffles of historical preference within each pair, none reproduced the focal gain. Preserving endpoint or year retained that gain in every replicate. Within-document shuffling cannot distinguish the mechanism here because no focal paper contains both directions. The [permutation summary](null_summary.tsv) and [all replicates](null_runs.tsv) preserve these results. No independent evaluation was opened and no experimental rule was promoted to production.
