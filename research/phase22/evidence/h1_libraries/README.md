# Temporal libraries with equal access to unlabelled molecules

On the H1 development archive the largest observed retrieval score came from a recovery-oriented AIGIS list with consensus voting restricted to peers with a different molecular scaffold. It gained 1,569 reported actives at ten and added 173 measured weak entries. The gain in MAP@10 relative to its Independent Prediction was 0.014102 with a descriptive 95% scaffold interval of 0.012440 to 0.015764. The same comparison against similarity voting on the same restricted library yielded 0.005094 (0.004230 to 0.005958).

| Starting list | Independent | All peers, equal votes | All peers, consensus | Other scaffolds, consensus |
|---|---:|---:|---:|---:|
| AIGIS historical recovery | 0.706275 | 0.718292 | 0.719214 | 0.720377 |
| AIGIS historical balanced | 0.697366 | 0.712039 | 0.712063 | 0.714219 |
| AIGIS selective offer | 0.667734 | 0.693373 | 0.690095 | 0.692271 |
| PPB3 mean | 0.528525 | 0.581928 | 0.566295 | 0.568126 |
| PPB3 max | 0.515554 | 0.579602 | 0.558901 | 0.560885 |
| PPB4 max | 0.505022 | 0.577190 | 0.553611 | 0.553793 |

The two right columns give the same peer operator to each predictor. The comparisons use historical lists with differing training resources and common evaluation targets. None of the competitor wrappers is an official release of a library-aware competitor. The PPB lists benefit substantially from neighbourhood information. The largest improvement observed for a PPB3 list was from 0.515554 to 0.579602 for the max variant. PPB3 mean reached the highest final PPB score in this search at 0.581928.

## What the accuracy gain costs

The denominator for MAP@10 and Hit@1 is 80,526 positive queries. Recall is the average fraction of reported active targets recovered per positive molecule. AP divides the precision sum at hits by the full known active count. The total recovery denominator is 109,324 associations. A separate sign archive contains 47,278 active and 5,396 weak measurements. Its narrower Kd slice has 1,141 active and 180 weak measurements and 29 panels with both signs. Panel preference compares every active and weak in that panel, gives half credit for ties (including two absences), then weights each panel equally. Missing measurements have no sign.

| Profile and library | Recovered | Weak entries | Kd active | Kd weak | Kd preference |
|---|---:|---:|---:|---:|---:|
| AIGIS historical recovery, single | 90,037 | 3,682 | 664 | 85 | 0.31055 |
| AIGIS historical recovery, full mean | 91,334 | 3,822 | 684 | 93 | 0.17850 |
| AIGIS historical recovery, other scaffolds | 91,606 | 3,855 | 688 | 94 | 0.15551 |
| AIGIS selective offer, single | 82,894 | 2,203 | 622 | 30 | 0.81055 |
| AIGIS selective offer, full mean | 87,640 | 2,868 | 675 | 59 | 0.90264 |
| AIGIS selective offer, other scaffolds | 87,293 | 2,778 | 671 | 53 | 0.87965 |

Recovery and discrimination can diverge. Other-scaffold consensus with the recovery list sacrifices Kd preference even as it recovers more actives. The [selective historical control](../h1/) has a different response gate and a concentrated Kd effect. Its library gains also bring additional weak returns. Neither branch should silently replace the other.

## Supply and steering

The 107,869 molecules share a vocabulary of 2,117 targets within a 2,637-column axis. The graph allows 107,767 eligible readers. Ineligible cases keep their original lists. Connectivity or identical principal fingerprints place structures in a common group by transitive closure. A single representative per group can speak, giving 107,029 speakers, and no reader receives votes from its own group. A clean analysis has 80,466 positive readers. Exact fingerprint similarities use five weighted Jaccard coefficients with weights 0.46, 0.18, 0.14, 0.12 and 0.10. Independent probes checked 100 neighbourhoods across ten layouts.

Random membership, chemistry-sorted membership, and mixtures of chemistry blocks stress the same voting rules. Chemistry sorting uses similarities to 1,792 unlabelled landmarks. Mixed rosters combine randomly selected groups of 16 from that ordering. A roster size is a nominal number of representative molecules, including the reader's representative. The last block may be smaller. The full panel and other-scaffold panel search the complete eligible speaker set. A different scaffold does not imply chemically remote neighbours.

Each rank receives mass proportional to rank raised to −1.2. In `mean12` the reader and up to 12 peers each have one vote. This equals averaging all their score vectors together. In `similarity12` the peers collectively receive one vote divided in proportion to their squared similarities, and the reader receives one vote. The nearest control gives one vote each to the reader and its closest neighbour. Four further rules use confidence under weak chemical similarity, target corroboration and agreement outside the candidate target. Consensus tempers mass from single unsupported outsiders. See the [voting kernel](../../studies/h1/elect22.cpp) for the exact equations. The ten base methods retain separate menus throughout.

## Evidence and limits

- [All 710 configurations](overall.tsv) include ten individual predictors and 700 library configurations. The [paired changes](paired.tsv) use the same individual model or the same roster with similarity weighting. The [panel summary](signed.tsv) gives Kd and all other mixed-sign panels separately.
- The 30,042 positive-query scaffold groups determine a cluster sandwich standard error on each paired AP difference. The interval does not correct for screening many methods or for correlations across scaffolds sharing a library. There are 1,898 mixed-sign panels across endpoints. Repeated reports on the same compound or study can correlate.
- These are retrospective, exploratory results. Earlier analyses informed the choice of methods. Graphs and forecasts used no receiving outcomes. All forecast files were sealed before the separate grading packet was staged. The study is distinct from the original fixed development folds and from the raw-input software.

## Reproduction with authorised historical assets

Start with the [archived menus](../../studies/h1/README.md). Run `external22.py` in that workstation layout. The input list and its receipt are under `results/h1/externalA`. Keep the measurement archive separate. On a Linux compute allocation, set `XXII` to a clean durable study directory, `SCR` to a fresh scratch directory, `XX` to the historical archive with `inputs/competition/response_a/public.npz`, `TMPDIR` to a private compilation directory, and `THREADS` to the CPU allocation. Use Python 3.11, NumPy, a C++17 compiler with OpenMP and a processor supporting POPCNT. The run records `PBS_JOBID` and `REL` as execution identifiers.

1. Stage the two menu files as shown in [the digest manifest](receipt.json). Run `python replay_libraries22.py menus`, then `python graph22.py graphA`. The first command checks both inputs, installs the corresponding menu receipt and has no outcome dependency.
2. Run `SLOT=1 python vote22.py graphA voteA 1` for all ten bases. The recorded execution instead used five independent shards, with a separate compilation directory for each.
3. Run `measurement22.py` in the historical workstation layout. Stage the two grading files under the paths in the manifest. Run `python replay_libraries22.py grade` from the study source directory. This verifies the archived prediction digests and graph payload, then binds the new execution receipt to the grader. The original reader checks the original run receipt directly. A compiler or environment difference that changes payload bytes requires a separately documented numerical replication.

Archive hashes, per-table export hashes and row counts are recorded with the results. Model inputs, query-level forecasts and raw outcome files require authorised archive access.

## Repeating the partitions

For the Phase XIX recovery predictor with consensus, a related group of 16 achieved nearly the same mean average precision as 1,024 randomly grouped molecules. The paired difference was −0.000143 (95% scaffold interval −0.001106 to +0.000820). This is a practical similarity in this archive. No formal equivalence margin was prespecified.

| Library | MAP@10 | Gain | Lower | Upper | SD across rosters | Positive runs of 12 |
|---|---:|---:|---:|---:|---:|---:|
| random16 | 0.706724 | 0.000449 | 0.000364 | 0.000535 | 0.000035 | 12 |
| random128 | 0.710332 | 0.004058 | 0.003403 | 0.004712 | 0.000119 | 12 |
| random1024 | 0.717481 | 0.011206 | 0.009876 | 0.012537 | 0.000140 | 12 |
| related16 | 0.717338 | 0.011063 | 0.010113 | 0.012013 | 0.000309 | 12 |
| related128 | 0.717464 | 0.011189 | 0.010229 | 0.012149 | 0.000397 | 12 |
| related1024 | 0.717492 | 0.011217 | 0.010248 | 0.012186 | 0.000312 | 12 |
| mixed128 | 0.717430 | 0.011155 | 0.010200 | 0.012111 | 0.000298 | 12 |
| mixed1024 | 0.717926 | 0.011651 | 0.010670 | 0.012632 | 0.000353 | 12 |

Related blocks of 16 exceeded random groups of the same size by 0.010614 (0.009693 to 0.011536). Against the similarity-weighted vote **within the same related blocks**, consensus gained 0.007102 (0.006570 to 0.007634). Its change versus Independent was positive on every repeat. It recovered an average of 1,071 additional reported actives and returned 106 additional weak results at ten. The mean baseline AP was 0.706275.

Grouping additional chemistry blocks with those 16 molecules to form a library of 1,024 raised mean AP by another 0.000588 (0.000510 to 0.000665). The new blocks included closer neighbours for 5.93% of eligible readers. These are heterogeneous additions. They do not establish robustness to adversarial distractors.

The paired intervals average each query's AP across 12 partitions before clustering by scaffold. The roster SD is descriptive. Neither quantity estimates between-dataset uncertainty. The choice of consensus and the starting list followed the first experiment. The repeated experiment varies library composition while keeping the same molecules and outcomes.

See the [design and commands](../../studies/h1/ROSTERS.md), [2,304 complete scores](partitions/replicates.tsv), [operator estimates](partitions/estimates.tsv), [paired contrasts](partitions/contrasts.tsv) and [nearest-neighbour changes](partitions/partitions.tsv). The generator verified 864 sample neighbourhoods directly. The preliminary failed build contributed no result.
