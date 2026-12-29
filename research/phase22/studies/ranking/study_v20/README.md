# Can the model distinguish molecules acting on the same target?

Phase XXII · 29 December 2026 · Experimental development results

Holding the receptor fixed removes a simple shortcut. A model assigning a constant score to each receptor earns exactly .5. The expanded graph and fingerprint specialist achieved **.72867** against **.59799** for the prior strict W specialist across 311 receptors. The gain survived a conservative scaffold screen. The evidence supports better discrimination across molecules than the older specialist. The models had different architectures and training banks, so this comparison cannot tell us how much protein information contributed.

## Common measurements

The original later development roster has 18,324 rows. We maintained the existing identity veto on row 15,874, leaving 18,323 on the same 2,117-receptor axis. We used all 31,224 unique measured interactions available for 18,049 of these molecules, including 18,125 active and 13,099 weak. Unmeasured interactions had no assigned polarity. Models received unsigned addresses. The assessment reader joined outcomes after scoring. This test includes measured targets outside all prediction lists. It does not estimate full retrieval MAP@10.

### Holding one receptor fixed

For each receptor, form active–weak pairs of different molecules from different existing chemical groups. Score 1 for a correct ordering, .5 for a tie and 0 otherwise. Average within receptor, then weight receptors equally. Of 408 receptors with both signs, 97 lack an eligible cross-group comparison. The remaining 311 involve 1,060 groups, with 15,797 measured molecules on those receptors.

| Minimum distinct groups per sign | Receptors | Comparisons | Expanded sign | Strict W | Difference, nominal 95% interval by receptor |
|---|---:|---:|---:|---:|---:|
| 1 | 311 | 864,982 | .72867 | .59799 | +.13068 [.08805, .17330] |
| 3 | 98 | 692,006 | .71021 | .60516 | +.10505 [.05442, .15569] |
| 1, broad whole-group screen | 189 | 143,077 | .72984 | .55496 | +.17487 [.11710, .23264] |
| 3, broad whole-group screen | 29 | 105,761 | .65693 | .55192 | +.10502 [.00455, .20549] |

The second row involves 10,617 measured molecules and 641 groups. Deleting each chemical group in turn, including all comparisons touching either member, gives a second 95% jackknife interval of [.05188, .15823]. We apply this check only where every omission preserves every receptor. The two intervals address different dependence structures. Neither accounts for all training or selection uncertainty. Among the larger-support panel, the deeper epoch-23 model with a quantitative auxiliary score reached .74011.

### Reversing the preferred receptor

For an unordered pair of receptors A and B we require at least one molecule active on A and weak on B and at least one with the opposite pattern. Compare the predicted margins score(A) − score(B) across the two sets of molecules. Ties receive half credit. Weight each receptor pair equally. Any receptor-specific constant in the score cancels. This is a harder test of whether the model recognises opposite preferences within the same pair.

| Eligibility | Receptor pairs | Molecules | Comparisons | Expanded sign | Strict W | Difference, nominal 95% interval by pair |
|---|---:|---:|---:|---:|---:|---:|
| Both directions | 120 | 3,760 | 132,911 | .70333 | .59947 | +.10387 [.03372, .17402] |
| Different chemical groups | 65 | 2,638 | 111,538 | .83121 | .72943 | +.10178 [.01589, .18766] |
| Different groups, excluding all groups with an active P10721 | 64 | 2,590 | 111,491 | .82857 | .72553 | +.10304 [.01581, .19026] |
| At least three molecules in each direction, different groups | 30 | 2,186 | 110,476 | .75372 | .67485 | +.07887 [−.04089, .19863] |

The first row uses 129 receptors and 134 chemical groups. Dropping all pairs touching any one receptor leaves differences from +.08452 to +.11508. These pairs still share molecules and receptors. The broad whole-group screen leaves 59 pairs, with +.07243 [−.02844, .17331], or 23 pairs if the compared molecules must also come from different groups, with +.16688 [.01948, .31429]. Changing the panel changes its difficulty. The larger effect on 23 pairs is exploratory.

### What training changed

**Strict W** means the older historical pair network's unary sign logit, labelled `pair_strict`. W is the shorthand for the signed-tail specialist here. The separate W source of supplementary records was added to the expanded bank later. The benchmark uses the strict checkpoint at epoch 12 from the 64-epoch delivered fit, with the running average of weights, five 2,048-bit ligand fingerprints and the receptor encoder with learned identity. It does not apply the pair head, empirical orientation adjustment or a ranked-list intervention at evaluation.

- Strict W starts with the existing C/P temporal eligibility mask. Within each historical identity and receptor it removes conflicting signs and retains the earliest eligible record with deterministic document and ligand tie breaks. Canonical forms with and without stereochemistry, neutral fragment parents, connectivity keys, registered identities and original and parent radius-two Morgan fingerprints screen the development structures. Historical links propagate through both component maps. The inherited veto and identity checks exclude 15 addresses, 13 identities and 247 observations including 23 active. The screened bank contains 440,770 identities. Of these, 52,614 have both signs, yielding 618,822 possible within-ligand active–weak pairs. The delivered fit uses all these eligible mixed identities. No internal historical fold is withheld from that fit.
- Each epoch samples one opposition per mixed identity. The loss combines soft pair ranking with a .45 smoothed empirical orientation offset, binary sign penalties weighted .15 and a smooth L1 potency-gap term weighted .85. Matching document, endpoint and source gives fivefold weight for 486,506 possible comparisons. Of those, 129,402 have both quantitative values. Their potency gaps are clipped to [−1, 5].
- **Expanded sign**, labelled `paired`, uses the epoch-19 molecular graph and fingerprint model's sign channel. Its training includes 934,782 screened donor components and 1,913,005 consolidated associations. The additional supplementary W records use a different activity definition. B adds exposure evidence. The identity audit covered all 21,856 development queries against the fitted components and 185,143 additional contributing aliases, with zero matching components under the implemented checks. Related analogues can remain. Some W and B dates are unavailable and W dates are compound dates. These are retrospective data. See [study 7](../../../evidence/ranking_selectivity/RELEASE.md) for the temporal limits.
- The `_joint` suffix within these diagnostic tables means sign plus half the quantitative channel from the same single-molecule fit. It has no connection to AIGIS Joint Prediction. `common` is the matched epoch-19 graph baseline, `chemical` suppresses four protein feature blocks while retaining learned receptor identity, and `reassigned` reassigns protein features. The `documented` arms use 787,533 dated donors. The separately refitted `transfer` arm screens shared nonempty Murcko cores in the historical component map and retains 860,988 donors. Its series screen predates the additional alias sensitivity below.

### Scaffold and training controls

Neither primary specialist removed all shared scaffolds during fitting. We therefore screened the evaluation cohort again using nonempty, non-isomeric Murcko scaffolds of neutralised parent structures. Of 18,323 queries, 18,297 have such a scaffold. Strict W representatives exclude 891 overlaps. The combined donor and alias index excludes 3,085. The broad source index includes 481,044 historical structures, 494,025 additional rows and 185,143 contributing aliases, counting input rows before any deduplication. It excludes 3,105 overlaps. The broad whole-group variant then excludes every existing chemical group containing any overlapping or empty scaffold. This leaves 10,372 queries in 766 groups. These are post-fit sensitivity panels with unchanged models.

The aligned graph baseline reached .72750 versus .72150 with the four protein blocks suppressed across 311 receptors. The paired difference was +.0060 [−.0184, .0303]. On the 120 reversals, the separately series-screened fit reached .7310 and reassigned protein inputs reached .7242 versus .6589 for the aligned graph baseline. Results against strict W should not be attributed to biological features alone.

Within each molecule, the expanded sign specialist ranked measured active targets over weak ones at .84822 against .81627 for strict W. The 6,119 mixed molecules contributed 10,753 comparisons. Equal weighting by molecule with a chemical-group sandwich interval gives +.03194 [−.03585, .09974]. Removing the three largest positive groups changes this difference to −.00780. A broad within-molecule advantage remains uncertain.

## Reproduction

Run `python -B verify.py` from this directory. The verifier checks the aggregate tables, source chain, selected counts and paired effects. The private assay data, fitted weights and per-query forecasts are not distributed. The exact digests and settings appear in [evidence.json](../../../evidence/ranking_receptors/evidence.json) and [training.tsv](../../../evidence/ranking_receptors/training.tsv).

- [receptors.tsv](../../../evidence/ranking_receptors/receptors.tsv), [reversals.tsv](../../../evidence/ranking_receptors/reversals.tsv) and [selectivity.tsv](../../../evidence/ranking_receptors/selectivity.tsv) report the expanded sign score minus each alternative on identical eligible measurements.
- [scaffolds.tsv](../../../evidence/ranking_receptors/scaffolds.tsv) gives all six evaluation screens. Roster counts precede the requirement for both outcomes. The model column contains the expanded sign score.
- [contrasts.tsv](../../../evidence/ranking_receptors/contrasts.tsv) supplies additional same-bank reference comparisons. All difference columns follow reference minus comparator. NA marks unavailable diagnostics.

The intervals are descriptive and conditional on the fitted models and exploratory study choices. There is no adjustment for multiple comparisons or seed variability. Independent reserved evaluations stayed closed. No production setting changed.
