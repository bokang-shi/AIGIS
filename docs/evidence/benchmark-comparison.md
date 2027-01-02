# AIGIS benchmark comparison

[Release 1.3.0 · Matched response ranking and regression checks](release-1.3.md)

## Frozen 1.2.0 comparisons

[Windows inference measurements](../inference-performance.md) cover speed and output parity. The development comparisons and runtime observations below retain their original configurations.

**31 December 2026** · [Manuscript evidence index](manuscript-index.md) · [Matched scores](matched.csv) · [Paired effects](contrasts.csv) · [Coverage and objectives](coverage.csv) · [External comparisons](external.csv)

## Additional targets for known compounds

The [ChEMBL 36 follow-up](additional-targets.md) tested recovery of later interactions for known compounds. In 96 compounds with a later active, the 24.7 method used in v1.2.0 scored **0.37642 MAP@10**. Eligible Agreement scored 0.25316 and H with refill scored 0.35421. The paired difference from H was inconclusive. The [aggregate table](additional-targets.csv) includes eight rankings and the measured weak returns across 176 graded compounds.

## Ordinary target prediction

AIGIS can retain a learned ten-target order and use the calibrated molecular model for evidence and Selective ranking. On the same 14,631 positive development queries, the learned order recovered **1,239 more measured actives** in Independent Prediction and **1,373 more** in Joint Prediction than the calibrated order. The cost was **790 and 964 additional measured weak returns**. That trade-off motivates separate Balanced and Selective objectives.

These results describe the individual components. An end-to-end accuracy estimate for the combined ordinary predictor remains open. The browser checks establish software operation. Independent evaluation reserves remain closed.

## Which claims apply to the release?

| Question | What the evidence supports |
|---|---|
| Which order should Balanced retain? | Use the learned order when available and eligible. The native model supplies the calibrated evidence and a tested order when the learned component cannot apply. |
| Can Selective recover some of the weak-return cost? | The earlier native study reduced weak returns at a small cost in actives. Its effect size cannot be applied to a different starting ten. |
| Does the broader catalogue improve accuracy? | The reviewed-catalogue study tests annual updates and transfer to unfamiliar proteins under its own evaluation protocol. Its population differs from the established benchmark. |
| Does the released application beat a named competitor? | The external studies assess specific research configurations. There is no direct comparison for the complete v1.2.0 application. |

## 1. Which ordering earns a place in the shared architecture?

**Matched later development panel.** Each method ranks ten of 2,117 eligible proteins for 18,323 inputs. The 1,322 linked chemical groups form four omitted folds, called roles, with 4,580–4,582 queries per role. Each Joint library here comprises an entire role. A protected identity overlap stays out. The records contain 18,125 measured active and 13,099 measured weak associations. Of the queries, 14,631 have at least one active and 6,119 have both signs.

| Prediction | Stored order | MAP@10 | Hit@1 | Recall@10 | Active in ten | Weak in ten ↓ |
|---|---|---:|---:|---:|---:|---:|
| Independent | Earlier kernel | .671951 | .622514 | .796396 | 14,199 | 6,687 |
| Independent | Calibrated | .675034 | .628528 | .796601 | 14,212 | 6,655 |
| Independent | **Learned** | **.771726** | .737749 | .866155 | 15,451 | 7,445 |
| Independent | Archived research maximum | .775119 | .742328 | .867120 | 15,470 | 7,456 |
| Joint | Earlier kernel | .710858 | .666462 | .825778 | 14,687 | 7,109 |
| Joint | Calibrated | .716624 | .673775 | .828275 | 14,748 | 7,014 |
| Joint | Learned, experimental 22-peer rerank | .827052 | .805618 | .899503 | 16,109 | 8,045 |
| Joint | **Learned, community admission** | **.827115** | .805618 | .900465 | 16,121 | 7,978 |
| Joint | Archived research maximum | .830748 | .809582 | .901335 | 16,141 | 7,951 |

The historical study names are *Agreement* for calibrated evidence and *H* for the learned prior. They identify archived measurements. Users choose prediction strategy, coverage, objective and optional response evidence. The [admission logic](../../src/aigis/release/admission.py) aligns query identifiers and protein accessions before using an order. The [library policy](../../src/aigis/release/provider.py) depends on the number of distinct molecular owners. For 2–22 distinct structures the learned component preserves the adaptive Joint order. For 23–28 it preserves the order with a 22-peer challenge. At 29 or more it applies the community order. All three require at most 160 submitted rows.

The [historical whole-role parent orders](../historical-roles.md) reached .826008 and .826475 Joint MAP for the adaptive and 22-peer versions. The .827052 row above applies a research rerank to the latter. The community result comes from a different admission policy. Historical libraries exceed the live learned component's row limit, so these estimates cannot be assigned to a small library based on size alone.

### How large are the matched differences?

Effects below subtract the right-hand reference from the learned order. Joint uses community admission unless specified. Intervals are nominal 95% paired intervals clustered over 1,050 chemical groups containing positives.

| Contrast | ΔMAP@10 | Interval | Queries improved / worse |
|---|---:|---:|---:|
| Independent vs calibrated | +.096692 | +.042843 to +.150540 | 3,321 / 872 |
| Joint vs calibrated | +.110491 | +.046104 to +.174878 | 3,147 / 818 |
| Independent vs archived maximum | −.003393 | −.007685 to +.000900 | 633 / 782 |
| Joint vs archived maximum | −.003633 | −.008039 to +.000772 | 464 / 686 |
| Joint vs 22-peer rerank | +.000063 | −.000324 to +.000450 | 104 / 148 |
| Learned Joint vs learned Independent | +.055389 | +.034720 to +.076058 | 1,995 / 690 |

The learned prior accepts raw molecular structures and comes within .004 MAP of each archived maximum on this roster. The maxima are stored development orders. Rebuilding the entire selected research pipeline for arbitrary new molecules remains unverified. The small gaps favour retaining a runnable ordering mechanism with a common identity check and calibrated evidence. The intervals do not establish equivalence.

**Why earlier numbers differ.** The original 21,856-input benchmark includes 18,164 positives, 3,532 additional earlier inputs and the protected later row. The corresponding research maxima were **.780165 Independent** and **.825286 Joint**. The same original orders restricted to the common later panel give .775119 and .830748 above. Subtracting one panel's MAP from another would mix composition effects into the model comparison. See the [earlier trajectory](../../research/phase22/evidence/trajectory/README.md) and [subsequent archived orders](https://github.com/bokang-shi/AIGIS/blob/001ff0a197123adbfd299d349df2fe39ecadd685/research/phase22/evidence/biology/screening/choicesA/scores.tsv).

### Do the mechanisms find different targets?

These are unique query–target associations within each sign. They describe overlap at ten, before application of the new Selective procedure.

| Prediction | Label | Learned only | Both | Calibrated only |
|---|---|---:|---:|---:|
| Independent | Active | 1,407 | 14,044 | 168 |
| Independent | Weak | 1,285 | 6,160 | 495 |
| Joint | Active | 1,492 | 14,629 | 119 |
| Joint | Weak | 1,573 | 6,405 | 609 |

A simple union would exceed ten positions. The calibrated model recovers some actives that the learned list misses, but its exclusive candidates also include measured weak associations. In Established Selective, ranks 1–3 are protected. The next seven compete with 38 additional calibrated candidates under a weak-evidence penalty. This keeps the same ranking problem and target budget. Optional response evidence annotates the result separately.

## 2. Where does the difference appear?

The stored maximum chemical similarity (`sim`) is a novelty proxy. These descriptive strata use fixed predictions. A Joint query keeps its original peers, even when they fall outside its reporting stratum.

| Subgroup | Positive queries | Independent calibrated → learned | Joint calibrated → learned | Joint ΔMAP@10 and nominal 95% interval |
|---|---:|---:|---:|---:|
| Similarity < .40 | 3,138 | .454041 → .671982 | .538355 → .800294 | +.261939 [.110560, .413319] |
| .40 ≤ similarity < .60 | 6,798 | .661964 → .750462 | .703963 → .807766 | +.103804 [.047864, .159743] |
| Similarity ≥ .60 | 4,695 | .841665 → .869180 | .854108 → .873056 | +.018949 [.005195, .032703] |
| Multiple actives | 2,278 | .622938 → .697232 | .644646 → .747985 | +.103339 [.021842, .184836] |
| Active and weak observations | 6,119 | .626011 → .800518 | .669068 → .887268 | +.218200 [.079249, .357151] |

The lowest similarity band contained 21.4% of positives and showed the largest gap. It persisted below .35 on 1,204 positives, with a Joint gain of .195196. The four role-specific Joint gains ranged from .026396 to .259290. Omitting any one positive chemical group left at least .083964 overall. These checks show heterogeneity and cannot isolate one cause of the advantage.

Among multi-active queries, learned Joint added 499 active and 16 weak returns. Among mixed-sign queries it added 1,044 active and 773 weak returns. The 3,418 weak-only rows never enter MAP and still contributed 191 additional weak returns. Always report measured weak counts alongside active recovery.

The incremental effect of *reordering the learned ten* is much smaller than the difference between the two systems. In the [fixed-rule transfer check](https://github.com/bokang-shi/AIGIS/blob/001ff0a197123adbfd299d349df2fe39ecadd685/research/phase22/studies/ranking/study_v18/README.md), roles 0 and 1 selected the recipes. Roles 2 and 3 supplied 7,234 positive queries. Reordering gained .000579 Independent and .000488 community Joint MAP. Both intervals crossed zero. The Independent rule returned 160 more weak observations in the top three. No top-ten membership changed.

## 3. Pharmacological selectivity and full-proteome evidence

[Coverage results](coverage.csv) retain the original policy identifiers. The first four rows come from the [established operating-mode study](../../research/phase22/evidence/operating_modes/README.md). The remaining rows use the [strict 2025 development study](../../research/phase18/RESULTS.md) with evidence through 2024 and a 20,429-protein reviewed catalogue.

| Population | Component and objective | MAP@10 | Hit@1 | Recall@10 | Active / weak at ten |
|---|---|---:|---:|---:|---:|
| Established later | Calibrated Independent Balanced | .675034 | .628528 | .796601 | 14,212 / 6,655 |
| Established later | Calibrated Independent Selective | .674788 | .628528 | .795587 | 14,193 / 6,387 |
| Established later | Calibrated Joint Balanced | .716624 | .673775 | .828275 | 14,748 / 7,014 |
| Established later | Calibrated Joint Selective | .716570 | .673775 | .827730 | 14,735 / 6,734 |
| 2025 supported | Independent Balanced | .678030 | .645996 | .754278 | 14,597 / 2,412 |
| 2025 supported | Independent Selective | .678626 | .647338 | .752414 | 14,541 / 2,332 |
| 2025 supported | Joint Balanced | .681066 | .647953 | .762963 | 14,788 / 2,568 |
| 2025 originally unfamiliar | Independent Balanced or Selective | .439953 | .429078 | .457447 | 129 / 117 |
| 2025 originally unfamiliar | Joint Balanced | .454644 | .429078 | .546099 | 154 / 137 |

**Established.** At a fixed budget of ten, calibrated Joint Selective removed 280 net weak returns and 13 net active returns. The corresponding Independent changes were −268 and −19. A negative weak-count change measures fewer known weak returns, without assuming that unmeasured replacements are active.

**Full proteome.** The supported panel contains 21,470 inputs and 17,884 positives. The originally unfamiliar panel contains 471 inputs and 282 positives. All 25 additional unfamiliar active returns in Joint came from one patent series. Some originally unfamiliar proteins gained measurements during the update. For the 210 positives still without new protein measurements, the annual comparison fell from .26619 to .25746 MAP. Evidence for broad zero-shot transfer remains limited. Full-proteome Joint supports Balanced only.

**Protein evidence.** In [controlled refits](../../research/phase22/evidence/biology/competition/README.md) on the later panel, five aligned protein views raised Joint MAP from .671705 to .698102 relative to a molecular-history control. The paired estimate was +.026396 [.002256, .050537]. Relative to equal-capacity reassignment the gain was +.024203 [.006195, .042212]. Aligned views retrieved 571 more active and 465 more weak associations than the direct control. This experiment changed information throughout candidate scoring, nomination and peer messages. The control retained signed historical assays. An end-to-end removal of all biological and pharmacological evidence from the released predictor remains unmeasured.

## 4. External benchmarks

The [65-row external table](external.csv) records the research configuration, competitor, unit, direction, effect and available intervals. Positive advantage favours AIGIS. Weak@10 reverses the sign because lower is better. Rows share data and some select different AIGIS configurations. A pooled win fraction would obscure these differences.

| Development task | Comparator | Sample | Metric | AIGIS | Other | Advantage | Design |
|---|---|---:|---|---:|---:|---:|---|
| Compound exclusion | MolTarPred refined | 3,574 queries | MAP@10 | .870768 | .826051 | +.044717 | S |
| Scaffold exclusion | MolTarPred refined | 3,574 queries | MAP@10 | .839557 | .779022 | +.060535 | S |
| Shared training folds | PPB3 single refit | 1,184,185 molecules | MAP@10 | .810701 | .763758 | +.046944 | M |
| Clean approved panel | PPB3 seven refits | 100 drugs | MAP@10 | .333612 | .318488 | +.015124 | M |
| ChEMBL 34 scaffold pairs | CMTNN 34 refit | 1,650,249 pairs | AUROC | .922625 | .893939 | +.028686 | M |
| BindingDB original split | ConPLex five refits | 13,289 pairs | AUROC | .950345 | .915761 | +.034584 | M |
| BioSNAP held protein | Komet, 18 forecasts | 5,340 pairs | AUROC | .924949 | .870825 | +.054124 | M |
| ChEMBL 16 sampled pairs | SwissTargetPrediction 2014 | 1,797 pairs | AUROC | .947516 | .937544 | +.009972 | S |
| Binding records | PPB4 active maximum | 47,278 active records | Active@10 | .823533 | .677376 | +.146157 | R |
| Binding records | PPB4 active maximum | 5,396 weak records | Weak@10 ↓ | .335619 | .357487 | +.021868 | R |
| PKIS1, 364 kinases | PPB3 mean | 123 positives of 184 | MAP@10 | .421657 | .599805 | −.178147 | R |
| Mixed target ordering by drug | DTA Atlas raw IC50 | 168 drugs | Macro AUROC | .865856 | .835795 | +.030060 | R |
| Mixed compound ordering by protein | DTA Atlas equal rank | 351 proteins | Macro AUROC | .802522 | .835847 | −.033325 | R |
| Double-cold BioSNAP | DrugCMF source | 907 pairs | AUROC | .852052 | .822000 | +.030052 | L |
| Double-cold BindingDB | DrugCMF source | 1,779 pairs | AUROC | .641046 | .702000 | −.060954 | L |

**M** denotes common training records and evaluation, with potentially different representations and training costs. **S** denotes a common evaluation with incomplete input parity. **R** compares differently trained systems or released outputs. **P** marks a local reconstruction, including the SuperPred comparison in the CSV. **L** is a published point of reference with no local competitor rerun. The approved-drug reference includes nonhuman and nonprotein targets. The sampled non-reports in BioSNAP have no demonstrated inactivity requirement.

The [matched Komet study](../../research/phase22/evidence/f5_receptor/komet/matched/README.md) gives a paired AUROC difference of +.054124 [.035286, .072961]. The [DTA Atlas results](../../research/phase22/evidence/response/README.md) depend on which side is ranked. The target-order advantage above has an interval from −.012724 to +.072845. A five-seed follow-up yielded .841452. The original BindingDB pair comparison and double-cold BindingDB comparison answer different questions.

## 5. Runtime and model resources

The 14 successful browser requests covered all seven supported combinations of strategy, coverage and objective, each with response off and on. Elapsed times ranged from 26.6 to 46.0 seconds for calibrated Established and from 13.4 to 106.3 seconds for Full proteome. These illustrate one Windows installation and mix singleton and six-row requests. They exclude fresh generation of learned admission. The [software evidence record](manuscript-index.md#software-evidence) separates these observations from the learned replay, historical GPU timings and peak memory measurements.

The paired installation also ran the learned path from raw SMILES. Fresh Independent and six-row Joint Balanced prediction reproduced 10/10 and 60/60 saved Windows positions in 458.55 and 656.67 seconds respectively. A Selective rerun of the same Independent request reused the verified order and returned ten annotations in 25.42 seconds. [Observed timings and interpretation](manuscript-index.md#software-evidence).

## 6. Interpretation and replay

Average precision sums precision at each recovered active in the first ten and divides by **all** measured eligible actives for that query. Hit@1 indicates a known active at rank one. Recall@10 is the proportion of known actives recovered. These three metrics average over positive queries. Active and weak totals include every query. Unmeasured pairs contribute to neither count.

[Replay script](replay.py) reads only known SHA-256 development packets. It checks role membership, row alignment and distinct eligible targets, then scores existing lists. Measurement uses paired query differences. For group $g$ with $n_g$ positive queries, let $s_g$ be the sum of their differences. With mean difference $\bar d$, $G$ groups and $N$ positives, the standard error is $\sqrt{G/(G-1)\sum_g(s_g-n_g\bar d)^2}/N$. Intervals use a Student quantile with $G-1$ degrees of freedom. They condition on the fitted models and peer layout. They omit selection uncertainty and do not account for all dependence across peers.

Authorised analysts can regenerate `matched.csv` and `contrasts.csv` in a fresh directory with Python 3.11, NumPy and SciPy. The four role files are `windows-0.npz` through `windows-3.npz`. The prediction packets and query records remain private.

```bash
python docs/evidence/replay.py --cohort bank_dev.npz --native held.npz \
  --leaders orders.npz --roles validation --output replay-output
```

The other two CSV files preserve selected aggregate rows from the 30 December benchmark archive. [Source identifiers and checksums](manuscript-index.md#source-map) distinguish them from the new matched calculations.
