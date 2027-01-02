# AIGIS · Manuscript evidence index

[Release 1.3.0 ranking comparison](release-1.3.md) covers the current additional-target decision. The historical index below preserves the 1.2.0 evidence base.

[Windows inference measurements](../inference-performance.md) cover speed and output parity. The development comparisons and runtime observations below retain their original configurations.

[Benchmark comparison](benchmark-comparison.md) · [Architecture](../architecture.md) · [Matched development results](matched.csv) · [Paired contrasts](contrasts.csv) · [External studies](external.csv)

This index connects each potential manuscript claim to its experimental unit, comparison and limitation. It covers work through 31 December 2026. All scientific comparisons used development evidence. No reserved independent evaluation contributed to selection, scoring or reporting.

## A defensible central claim

On the historical human-protein development panel, learned admission improved active recovery, especially for compounds with low similarity to the reference collection. It also returned more measured weak interactions. A separate controlled experiment showed that correctly assigning protein information improved competition across all 2,117 eligible proteins, even against a control with equally many features. Joint Prediction added value on a distinct annual cohort of compounds with unfamiliar frameworks.

These three observations come from different experiments. Their effects cannot be summed into an accuracy estimate for the combined release. The main figures should identify the fitted system and development population in every panel.

## Additional targets for previously measured compounds

The [ChEMBL 36 follow-up](additional-targets.md) asks whether a recognised compound has further recorded actives outside its earlier target history. Excluding known pairs before selection improved Agreement. The integrated method then gained 0.12326 MAP@10 over eligible Agreement, with a paired 95% interval from +0.05155 to +0.19949. Report the additional six weak returns alongside the extra eight active returns. The interval against H with refill includes zero.

Use the [aggregate table](additional-targets.csv) for this separate development study. Keep its 96 positive compounds distinct from the historical retrieval panel. [Software parity](../inference-performance.md#additional-targets-in-120) verifies installation behaviour.

## Main figures and tables

| Display | Question and recommended comparison | Primary evidence | Essential accompanying result |
|---|---|---|---|
| **Figure 1 · Architecture** | How does one molecule or a library become a ranked list of ten? Follow the six stages from molecular input to optional response annotation. | [Architecture](../architecture.md), [admission and identity matching](../../src/aigis/release/admission.py), [ranking](../../src/aigis/release/established.py), [output contract](../../src/aigis/release/contracts.py) | Show the supported-protein and transfer mechanisms within the stages. Report the actual admission basis. Distinguish relative ranking evidence from assay response. |
| **Figure 2 · Matched retrieval** | What changes on the same 18,323 queries? Pair the calibrated and learned orders for Independent and Joint Prediction. | [All 11 orderings](matched.csv), [paired effects and overlap](contrasts.csv), [replay](replay.py) | Show 14,631 positive queries for MAP and all queries for counts. Include 3,418 weak-only rows in the latter. Report ΔMAP of +.096692 and +.110491 with +790 and +964 net measured weak returns. |
| **Figure 3 · Generalisation** | Does the library help when fitting ends before the query year? Compare the same models with and without access to unlabelled peers. | [2023 debut cohort](../../research/phase22/evidence/ranking_year/README.md), [library composition](../../research/phase22/evidence/joint/repeated/README.md) | Of 32,666 molecules, 25,379 were positive. MAP increased from .589119 to .603265. The paper-clustered change was +.014146 [.004993, .023299]. Among 23,227 positives on new frameworks it was +.014580 [.004676, .024484]. |
| **Figure 4 · Protein information** | Does aligning biological evidence improve nomination and ranking when chemical contacts are held fixed? | [240 refits](../../research/phase22/evidence/biology/competition/README.md), [520 alignment fits](../../research/phase22/evidence/biology/blocks/README.md) | Compare direct molecular history, reassigned protein evidence and aligned evidence. Include the active and weak counts, the family-and-support control and the separate contact intervention. |
| **Figure 5 · Response and selectivity** | Does improved target ordering imply better pharmacological discrimination in both directions? | [DTA Atlas](../../research/phase22/evidence/response/README.md), [five-seed sensitivity](../../research/phase22/studies/response/ORDERED.md), [six screening arms](../../research/phase22/evidence/h6/README.md) | Report target ranking by drug, compound ranking by protein and opposite preferences separately. The best models and denominators differ. |
| **Table 1 · Matched competitors** | Can AIGIS improve prediction using the same training records? | [Clean approved drugs](../../research/phase22/evidence/c2/README.md), [matched held-protein comparison](../../research/phase22/evidence/f5_receptor/komet/matched/README.md), [external table](external.csv) | Start with comparisons labelled M. Separate historical systems, local proxies and literature-only comparisons. Give the target universe and clarify where negatives are sampled non-reports. |
| **Table 2 · Coverage and transfer** | Which results survive competition against familiar proteins? | [Strict 2025 panel](../../research/phase18/RESULTS.md), [coverage scores](coverage.csv), [annual competition](../../research/phase22/evidence/discovery/ADMISSION.md) | In 2025, all 25 additional originally unfamiliar active hits came from one patent series. The annual unfamiliar-only list and shared top ten answer different questions. |
| **Table 3 · Software behaviour** | Which operations have actually run on raw structures? | [Software evidence](#software-evidence), [release checks](../release-verification.json), [historical timing](../historical-throughput.md) | Distinguish an end-to-end request from a replay of verified intermediate orders. Report input count, distinct owners, memory and response coverage. |

## Supporting analyses

### Protein information, chemistry and assay history

- **Direct comparison.** In [all-target competition](../../research/phase22/evidence/biology/competition/README.md), correctly aligned biological information gained +.018296 Independent MAP [.001878, .034714] and +.026396 Joint MAP [.002256, .050537] against direct molecular history. Relative to reassignment, the gains were +.014976 [.001640, .028313] and +.024203 [.006195, .042212]. The chemical contact learner stayed fixed. Target-specific historical ligand and signed assay evidence were available in the control.
- **Where the signal enters.** The [peer experiment](../../research/phase22/evidence/biology/README.md) gained .017417 Joint MAP on whole-role libraries. Donor ranking accounted for about .01295 in that intervention. The [family-and-support control](../../research/phase22/evidence/biology/blocks/README.md) retained a functional-alignment benefit of +.010944 Independent and +.017566 Joint over the mean of 32 reassignments.
- **Evidence types.** In the [matched molecular refits](../../research/phase22/evidence/biology/molecular/contrasts.tsv), aligned versus reassigned Independent MAP differences included annotation mixtures +.014263, functional mixtures +.014037, family +.013407, sequence +.011367, regional domains +.007580, language representations +.005756 and physical interactions +.003839. Their inputs overlap. The [competition study](../../research/phase22/evidence/biology/competition/README.md) found no clear gain from adding all five views to function and annotation alone.
- **What was removed.** Dropping an assay-relation graph leaves the historical molecular observations in place. That Joint contrast, adding the assay graph to biological views, was −.002659 [−.009080, .003761]. A downstream graph intervention answers a narrower question than refitting without biological features throughout. Neither estimates the effect of removing every biological and pharmacological input from 1.1.0.
- **Weak-return trade-off.** In a separate two-view experiment with protein-informed contacts, an eightfold cost on measured weak rivals raised Joint MAP from .702734 to .704465, with 36 more active and 240 fewer weak returns. This is a research fit. The [established Selective rule](../../research/phase22/evidence/operating_modes/README.md) instead changes the ranking of offers after protecting the first three positions.

### Library composition and unfamiliar chemistry

The [similarity strata](matched.csv) use recorded maximum chemical similarity. They do not impose a scaffold exclusion. In a separate temporal comparison, the [new-framework cohort](../../research/phase22/evidence/ranking_year/README.md) supports a direct test of chemistry first appearing in 2023. Joint recovered 330 more measured actives across the whole annual cohort and also returned 353 more measured weak interactions.

The [repeated library study](../../research/phase22/evidence/joint/repeated/README.md) varied peer sets on the same 18,323 queries. At 93–96 distinct owners, the response-and-geometry rule reached .689839 MAP on hashed libraries, .700758 near a chemical seed and .690891 on dispersed libraries. The planned protein-alignment comparison across 12 allocations gave +.002950 [−.000021, .005921]. Reallocating the same queries does not increase the number of independent observations. These results describe that study's fitted models.

### Novel proteins and double-cold prediction

- [Annual discovery](../../research/phase22/evidence/discovery/ADMISSION.md) recovered 121 of 2,748 unfamiliar active associations using annual neighbourhoods, compared with 82 for the earlier reference. Weak returns changed from 46 to 51. Under full competition, unconditional replacement lost 359 net active returns. A stricter gate recovered 23 new actives while displacing two, for a net +21 with three fewer weak returns. Overall MAP moved from .563691 to .563717.
- [BioSNAP held protein](../../research/phase22/evidence/f5_receptor/komet/matched/README.md) used 5,340 pairs on 436 held proteins. Matching 18 base forecasts yielded 84 more reported interactions and 116 fewer sampled non-reports called positive than Komet. The underlying label records a report. Sampled non-reports are unverified negatives.
- [Repeated double-cold exclusions](../../research/phase22/evidence/crossed/README.md) reused 14,928 BindingDB pairs and 9,766 BioSNAP pairs across six allocations. In the [donor sensitivity analysis](../../research/phase22/evidence/crossed/PERMUTATIONS.md), BindingDB reached .714970 AUROC and .590308 AP with distinct auxiliary exclusions. The respective changes of +.002591 and +.005592 both had intervals crossing zero. Extra donor data and different exclusions preclude comparing .714970 directly to the DrugCMF literature figure on 1,779 pairs.

### Competitors and response evidence

[One fixed order across endpoints](../../research/phase22/evidence/h1_slate/README.md) led numerically in 55 overlapping historical comparison cells. Binding aggregates include Ki, Kd and IC50 records. Weak Kd exclusion led by only one return and changed direction after removing two influential sources. Preserving the same list across endpoints is methodologically stronger than choosing a separate rule for each metric.

[Response ranking](../../research/phase22/evidence/response/README.md) gave .865856 mixed target-order AUROC over 168 drugs. The [repeated follow-up](../../research/phase22/studies/response/ORDERED.md) reached .841452 against a previous .848434 reference. Across 351 proteins the selected AIGIS compound-order AUROC was .802522, ahead of raw Atlas at .778019 but behind the transformed comparator at .835847. The [six-arm ordering study](../../research/phase22/evidence/h6/weighting.tsv) also separates single choices from ordering opposite preferences. These comparisons evaluate research scores. They cannot calibrate an application response margin as a probability or an affinity.

## Software evidence

**Windows 1.1.0 browser observations.** These are individual elapsed times from the local workspace on 30 December. Established requests used calibrated evidence across two sessions, one with a startup memory limit and one configured without the learned prior. The reviewed catalogue uses its own fitted evidence. Response coverage counts issued positions with an available annotation.

| Coverage | Strategy and objective | Rows | Response off, s | Response on, s | Margins with response on |
|---|---|---:|---:|---:|---:|
| Established | Independent Balanced | 1 | 39.900 | 31.419 | 10 / 10 |
| Established | Independent Selective | 1 | 28.987 | 29.009 | 10 / 10 |
| Established | Joint Balanced | 6 | 31.427 | 30.212 | 60 / 60 |
| Established | Joint Selective | 6 | 26.620 | 45.995 | 60 / 60 |
| Full proteome | Independent Balanced | 1 | 106.255 | 78.486 | 5 / 10 |
| Full proteome | Independent Selective | 1 | 57.925 | 13.351 | 5 / 10 |
| Full proteome | Joint Balanced | 6 | 92.954 | 68.827 | 39 / 60 |

Across the seven pairs of requests with response disabled and enabled, all 220 target positions, ranking scores and Selective priorities agreed. The six-row input contained six distinct structures. Timings run from the Predict action to availability of the exports and mix first and later requests. They are unsuitable for estimating throughput or comparing model speeds under controlled conditions. A missing annotation contributes no numerical evidence.

**Fresh learned admission on Windows.** The [single input](../../examples/research/single.json) went through the installed browser and the [six-compound library](../../examples/research/library.json) through the command line. Both used raw structures, the GPU molecular encoder, CPU proposal and the common calibrated panel. These results measure execution and reproducibility on unlabelled structures.

| Request | Observed elapsed | Agreement with independently stored Windows order | Rank 1 for example-01 |
|---|---:|---:|---|
| Independent Balanced | 458.55 s | 10 / 10 | O60885 |
| Joint Balanced, 6 rows | 656.67 s | 60 / 60 | Q15858 |
| Independent Selective, response enabled | 25.42 s | 10 / 10 against the Selective replay | O60885 |

The last request reused the first request's verified proposal in the same private session. It preserved the protected three and returned ten response margins. The second timing runs from the private CLI log creation through the verified output receipt. The first and third are measured from the browser's Predict action to export availability. These tests do not estimate MAP. The full-proteome extension has no learned Established proposal.

**Learned admission replay.** A verified one-row Independent order and a six-row Joint order were supplied to the integrated ranking code with response enabled. Balanced reproduced all 70 positions. Selective preserved all 21 protected positions. It retained 59 of the 70 original members and kept 39 positions unchanged. All 70 positions received response annotations under each objective. The four timed ranking and verification steps took 35.17 and 36.48 seconds for Balanced, then 28.99 and 34.64 seconds for Selective. These timings exclude generation of the learned order. A historical Windows raw-input check for the learned component alone took 551.087 seconds for one Independent query and 703.576 seconds for six Joint queries. Neither measurement is a forecast for a new combined request.

**Why the displayed rank matters.** In the seven Balanced lists, nine of 70 admitted query–protein pairs fell outside the native 112 offers. In each list, the calibrated ranking score increased at least once when moving down the displayed ranks. The reported rank incorporates the learned order. Sorting by a component score changes the prediction. Read the [ranking implementation](../../src/aigis/release/established.py) alongside these observations.

**Memory and assets.** The [earlier release measurement](../release-verification.json) recorded 2,591,640 KiB peak single-process memory for a cold calibrated singleton and 2,599,804 KiB for a six-molecule library. The corresponding audited calibrated inventory was 299 files and 4,573,858,261 bytes. A historical CPU stage using a precomputed molecular prefix recorded a largest process of 41,733,180 KiB. The [CUDA measurement](../historical-throughput.md) records 8.73 GiB for the molecular heads in an L40S fixture. The separate local learned-component inventory recorded 2,042 files and 36,114,826,026 distinct bytes. These scopes overlap. File size, host memory and accelerator memory are separate quantities. No complete 1.1.0 peak-memory measurement is available here.

The [verified role transfer](https://github.com/bokang-shi/AIGIS/blob/001ff0a197123adbfd299d349df2fe39ecadd685/research/phase22/evidence/ranking_portable/headline.tsv) and the local ordering replay agree on 549,690 positions across three orders, four roles and 18,323 development inputs. That comparison fixes upstream evidence. Rank agreement across different hardware for fresh raw molecules requires its own test.

## Source map

| File | Scope and lookup |
|---|---|
| [matched.csv](matched.csv) | 11 orderings × 12 panels. `all` is the common later cohort. The three .40/.60 bands partition it. The <.35 sensitivity is nested. Multi-active and mixed-sign rows overlap. Blank MAP, Hit and Recall denote a zero-positive stratum. |
| [contrasts.csv](contrasts.csv) | Eight paired comparisons × 11 positive-bearing panels. Effects use left minus right. Overlap counts appear only on the full cohort. `omit_one_min` and `omit_one_max` delete one chemical group at a time without recomputing peers. |
| [replay.py](replay.py) | Seven SHA-256-locked development packets, consisting of one cohort, one calibrated prediction packet, one research-order packet and four role replays. [Scoring definition and command](benchmark-comparison.md#6-interpretation-and-replay). |
| [coverage.csv](coverage.csv) | Table 01 of the 30 December archive. R01 identifies the [later native panel](../../research/phase22/evidence/operating_modes/metrics.tsv). R07 gives strict annual Independent policies. R08 gives corrected Joint outputs and R09 verifies the unfamiliar-panel invariance. See [annual results](../../research/phase18/RESULTS.md). |
| [external.csv](external.csv) | Selected rows of archived tables 04, 05 and 06. `04_R…` and `05_R…` preserve study identifiers. `06_row_N` uses one-based data rows, excluding the header. Positive advantage favours AIGIS. The source column preserves archive lookup codes. Blank bounds mean no interval was carried into that row. |

### Archive checksums

These hashes identify source tables from *AIGIS Master Competitive Benchmark v1.0.0*, 30 December 2026. The public CSVs above contain selected aggregates, so their own hashes differ. Per-query inputs, fitted assets and operator logs remain private.

| Original table | SHA-256 |
|---|---|
| `01_local_release.csv` | `1113216177694cb5d2f2c7392a35029baa545932d6e1e9f33ae3c575a682aa73` |
| `04_historical_480_with_followup.csv` | `fd7825d43aea0cb48d770306b56662065206a51c674a8e995d079d926f9dc65b` |
| `05_followup_23.csv` | `a53197fcbe0555e3a86358f14818177bb5fb8963e7c66aa63aec7c091f3e1dfb` |
| `06_external_series.csv` | `33bdfaa8e6e6393bb2a23fae788cefb58f025112023a1b5eb24c500b4052a157` |

## Evidence still needed

A release-level study should freeze admission eligibility before scoring. Report learned and calibrated use by coverage, library size, historical overlap and available resources. Compare Balanced and Selective on exactly the same eligible queries, with paired active and weak changes at ranks 1, 3 and 10. Repeat realistic library sizes under fixed allocation seeds. Keep measured response tasks, sampled non-report classification and retrospective retrieval separate. Record end-to-end time and memory for both a new and a repeated request. These are remaining validation questions, without any change to the independent reserve.
