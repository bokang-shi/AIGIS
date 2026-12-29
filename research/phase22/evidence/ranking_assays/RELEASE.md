# AIGIS | Candidate-level selectivity on the original development catalogue

29 December 2026 · Phase XXII · Fixed benchmark · Research only

## Decision

Keep the existing retrieval orders. A separate historical sign score improves the ordering of requested assay pairs, particularly where Independent Prediction left both targets off its top ten. The supplied formula can score a new target even when its measured status is unknown. The best existing sign model given the same first target is a close competitor. No production change is justified on these data alone.

## Comparable populations

The later eligible block contains 18,323 query rows in four held roles. Exactly 18,049 have a measured target, totalling 18,125 active and 13,099 weak observations. Among them, 6,119 molecules have both signs, with 7,617 active and 8,447 weak observations, 10,753 opposite-sign comparisons and 246 chemical groups. Earlier queries and the vetoed row are unchanged in whole-benchmark retrieval results.

**Pooled AUROC** compares active and weak addresses, including comparisons across molecules. **Within** scores the fraction of active targets beating weak targets on the same molecule and averages once per mixed molecule. Both give half credit to ties. A rank-only control ties every off-list target. **Macro** first computes AUROC for each receptor with both signs and averages equally over these receptors. These are development measures on the original catalogue. Separate drug panels and other endpoints have different populations.

| Scoring rule | Overall AUROC | Mixed AUROC | Within | Mixed macro |
|---|---:|---:|---:|---:|
| Legacy sign head with highest pooled AUROC | .822857 | .825198 | .845663 | .645732 |
| Independent ranks | .768918 | .803861 | .869118 | .629257 |
| Independent leader + legacy sign | .842636 | .875569 | .891119 | .668347 |
| Independent leader + unconditional mean | .834748 | .878351 | .893588 | .677125 |
| Independent leader + history | .834358 | .876951 | .900931 | .682653 |
| Joint ranks | .789565 | .852633 | .904932 | .641430 |
| Joint leader + legacy sign | .852275 | .899969 | .904584 | .667659 |
| Joint leader + unconditional mean | .842273 | .893738 | .907970 | .678664 |
| Joint leader + history | .843387 | .897644 | .914875 | .689556 |

The preceding rank forecasts are the experimental W-sensitive Independent and Joint orders. Their signed row manifests are included. The legacy control uses the Phase XX adapt_A arm named none, one of nine archived models. The name is a model identifier. It establishes no complete biology-off comparison. The unconditional mean and history control both use the same two refitted sign inputs.

On mixed addresses, the leader plus history score gains .073091 in Independent pooled AUROC (95% interval .028580 to .117601) and .045011 in Joint (.004301 to .085720) against rank-only controls. Within-molecule gains are .031812 (.003457 to .060168) and .009943 (−.012998 to .032884). Against the same first nomination plus the legacy sign head, mixed AUROC differences are only .001382 and −.002325, both uncertain. The highest pooled AUROC on all observations in this comparison comes from the legacy sign with the Joint winner. History looks most interesting for within-molecule and equal-receptor comparisons.

## Three distinct scoring questions

1. **Direct pair preference.** Let g and r be the conditional active sign logits from the expanded historical graph and earlier response specialist. For receptors t and u, check whether C/P history contains at least two independent identity components with t active and u weak, and at least two with the opposite signs. If so, use the mean of their two logit differences. Otherwise use g(t) − g(u). The resulting pair relation can contain cycles. The historical counts and both model inputs are independent of the requested assay roster.
2. **A scalar score for any requested receptor.** Check each of the other targets in the pre-issued top ten. If any has at least ten recorded opposite-sign comparisons with the requested receptor, counting both directions together, let h be the mean of g and r. Otherwise use g. The score is the indicator of being the retrieval leader plus 0.96 times the logistic transform of h. The indicator separates the leader from other targets. The score can exceed one and is unsuitable as a probability.
3. **A strictly order-preserving extension.** Keep all issued top-ten positions at scores 12 minus rank. Score every unlisted receptor by the logistic transform of its sign logit, using the two-direction rule against the highest other nominee. This resolves ties outside the list. The original top-ten retrieval metrics are unchanged. Independent within-molecule concordance rises .869118 → .885334, a gain of .016215 (.003784 to .028647). Joint rises .904932 → .906721, a gain of .001790 (−.002484 to .006063).

## What pair preference explains

Before joining the evaluation signs we issued all 22,406 unsigned pair contrasts among measured addresses. Only 10,753 comparisons had opposing signs. The direct pair rule scores .875194, compared with .833190 for graph alone, .816274 for response alone, and .835641 for their unconditional mean. Its gain over graph is .042004 (.001504 to .082505) with 533 improved and 268 worsened molecules. Omitting the three most favourable chemical groups reduces the gain to .009713. The gain over the unconditional mean appears in all four role blocks, with aggregate .039553 (−.002080 to .081186). In the low-similarity subset below .4, the rule scores .903134 versus .857466 for graph across 1,667 molecules and 70 groups. Requiring independent confirmation from W scores .877143 overall.

Without a single historical discordance the graph scores .888654 against .563244 for the specialist. On well-covered contests with two reversals each way, the specialist scores .857760 against .814953 for graph, with .870122 for the mean. On a different test of reversal, discrimination of opposite ligand preferences within the same 120 observed receptor pairs, macro AUROC is .64020 for the repeated rule versus .65894 for graph alone. The mechanism is most convincing as a route to choose which scorer to use for a given contest. It does not uniformly solve receptor-specific reversals.

When both members are already retrieved, the Independent ranking wins .916167 to .890242 over direct pair preference on 5,929 contrasts. Joint wins .935796 to .888197 on 6,312. Where neither appears, the same comparison is .500000 to .655923 in Independent on 1,262 contrasts and .500000 to .479129 in Joint on 805. These restrictions change which molecules and pairs contribute. A mixed molecule can contribute to more than one exposure category. Across 68 separate order challenges in each mode, none materially improves whole-benchmark MAP. The strongest Independent challenge removes four weak first nominations at unchanged active counts and essentially unchanged MAP.

## Controls and limitations

All signs use the fixed historical component screens described in the preceding study. C/P responses are dated through 2023. The wider W source uses registered compound dates and has incomplete timing of individual assays. B contributes exposure without an imputed activity sign. The graph has 934,782 eligible historical donor components before the graph-specific encoding screen. The earlier response variant named strict denotes its supervision design. It shares the identity exclusions for query-related donors and preserves the earlier policy for coalescing historical components. These are retrospective controls. The procedure does not demonstrate a prospectively validated temporal split.

Confidence intervals are paired, conditional on each chosen rule, clustered on original chemical groups with a finite-cluster correction. Pooled ROC differences use first-order two-sample influence values. The fixed receptor-pair contrast clusters over receptor pairs. Joint messages couple molecules within libraries, and the intervals do not resample whole libraries or account for selection. The search produced 37 pair rules, 148 scalar sign rules, 378 scoring combinations and 136 ranking proposals. A source reassignment or missing biological channel in a single head cannot isolate end-to-end biological attribution. The independent reserved evaluation remains closed.

## Tables and evidence

- **pair_preferences.tsv** records direct preferences and uncertainty, with differences calculated as repeated history minus each alternative. **chemical_groups.tsv** reproduces the molecule-weighted contrasts and concentration of gains. **direction_reversal.tsv** uses equal receptor-pair weights.
- **sign_models.tsv** records scalar sign controls against the unconditional mean. **ordered_assays.tsv** records score differences against the corresponding rank-only control. **matched_scores.tsv** records the primary historical score minus each named alternative, including nine prior models and same-leader controls. In that table higher and lower count molecules where the primary wins and loses.
- **rank_exposure.tsv** separates retrieval budgets and coverage masks, including both targets, either target and neither. **retrieval.tsv** restores the full 21,856 original rows and 18,164 positive-query denominator. It reports actual rank changes and every sealed menu hash.
- **evidence.json** traces code, development axes, input manifests, models and outputs. Only aggregate data and checksums are published. The companion study package includes a verifier and a portable history operator.
