# What changes when a molecular neighbour can pass on receptor evidence?

The cleanest effect of biology in this experiment was a better message from the neighbouring molecule. On the later development bank, Joint Prediction with aligned protein information gained **0.01742 MAP@10** over the molecular-history control. Changing the donor's ranking accounted for 0.01295 of that difference. The contact model alone offered little evidence of receptor specificity once the extra features were reassigned.

## What was held fixed

Each of 18,323 queries faced the same 2,117 supported receptors. A known alias at address 15,874 stayed excluded. Four omitted roles keep the receiving group's measurements out of training. MAP@10 and average recall use the 14,631 queries with a measured active, counting every active in the denominator. There were 18,125 active and 13,099 weak query–receptor pairs. The preference measure uses 6,119 queries with both signs, covering 10,753 contrasts. It gives half credit if both receptors fall below the tenth position. The separate full-score preference can order those ties.

The direct model uses 83 historical molecular columns, including signed ligand neighbours, measured assay responses and local chemical estimates specific to each target. Its peer learner uses only 16 chemical descriptors. Removing the receptor graph changes the molecular fit across **all targets**, the source of the 112 transported scores, the receiving order, and the contact training. Activity labels and target-specific historical chemistry remain necessary. A comparison with a label-free model would ask a different question. This intervention measures the effect in a controlled development branch. The original two-bank predictor, later archived specialists and the installed raw-molecule models have different inputs.

## Independent Prediction

| Refit | MAP@10 | Recall@10 | Active at 1 | Weak at 1 | Active at 10 | Weak at 10 | Active at 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chemical history | .627891 | .743522 | 8,512 | 1,346 | 13,291 | 6,257 | 15,991 |
| Assay relationship | .630929 | .749000 | 8,496 | 1,327 | 13,462 | 6,583 | 16,351 |
| Functional mixture | .641837 | .772505 | 8,612 | 1,332 | 13,799 | 6,634 | 16,334 |
| Extended biology | .641824 | .765581 | 8,648 | 1,331 | 13,693 | 6,750 | 16,390 |
| Reassigned extended | .630771 | .748843 | 8,537 | 1,360 | 13,380 | 6,288 | 15,983 |
| Extended and assay | .640515 | .765835 | 8,620 | 1,352 | 13,712 | 6,780 | 16,426 |

The [molecular table](molecular/summary.tsv) covers 54 graph conditions, each trained four times, plus the earlier native reference. Extended biology gained .013933 [.004356, .023511] over direct and .011053 [.004084, .018023] over reassignment. The functional mixture gained .014037 [.005387, .022687] over its reassignment. In the combined model, reassigning biology cost .013219 [.003316, .023122] while reassigning the assay graph cost .002110 [−.002433, .006653]. The nominal 95% intervals use paired changes clustered by chemical group. These are exploratory estimates after many comparisons.

### Which inputs help?

The [matched contrasts](molecular/contrasts.tsv) compare a relationship matrix with itself after moving both axes before fitting. The biological annotation mixture led the aligned-minus-reassigned differences at .014263, followed by the functional mixture at .014037 and family at .013407. Sequence gained .011367, regional domain features .007580, language representations .005756 and physical interactions .003839. Components overlap, so their differences cannot be added. The functional mixture weights family, function, pathway and physical interaction by .22, .31, .20 and .27 respectively.

One negative control matters. Replacing the cavity-like regional embedding with a control region **raised** the extended score to .643482. The aligned minus control contrast was −.001657 [−.005312, .001997]. Regional embeddings have predictive value, but these data cannot establish that the cavity location itself is informative.

### Where are the gains?

In the [pair-level analysis](slices/slices.tsv), the functional model rescued 532 actives ranked 11–96 by direct chemistry and another 124 below 96. It displaced 148 from the original ten. IC50 contributed 459 of the 508 net additions, Kd 28, Ki 20 and mixed records one. Each query–target pair appeared once. In the highest third of functional similarity to a chemically nominated witness, there were **506 more active and 300 more weak hits**. In the lowest third, both counts fell. Sequence similarity to a witness showed a similar concentration, with 483 more actives in the top third. These are differences in event counts, conditional on measured status. The [stratification plan](../../studies/biology/SLICES.md) explains which groups depend on the original ranking.

Functional MAP improved by .031370 [.010936, .051803] among queries with both outcomes and by .028587 [−.004779, .061954] among 1,204 positives with archived maximum similarity under .35. Full-score preference rose from .723232 to .793351, but the paired interval on that .070119 change spans zero. One omitted role gained .235361. Omitting the three groups with the largest favourable totals leaves .009518. Top-ten preference gained .029302 [.001745, .056859].

## Joint Prediction

The entire library in each role, one speaker per molecular owner and up to 24 chemical neighbours define the primary comparison. No second set of model-chosen neighbours participates. Under these conditions direct chemistry reached .675107 and aligned biology reached .692524. Reassignment of both the molecular and contact inputs reached .678474. The aligned advantage over reassignment was .014050 [.005160, .022941]. The four role differences over chemistry were +.000657, +.018593, +.021349 and +.029319.

| Supplied libraries | Direct | Extended | Difference | Nominal 95% interval |
|---|---:|---:|---:|---:|
| Whole role | .675107 | .692524 | +.017417 | [.005248, .029586] |
| Hashed, about 96 owners | .642104 | .661974 | +.019869 | [.004138, .035601] |
| Chemically close, about 96 | .658614 | .674808 | +.016194 | [.003518, .028871] |
| Dispersed, about 96 | .641963 | .660345 | +.018382 | [.002214, .034550] |
| Hashed, about 512 | .657159 | .678067 | +.020908 | [.002759, .039058] |

These [five layouts](peer/allocation.tsv) reuse the same outcomes. They are sensitivity checks on library composition. The aligned version found 444 more active pairs, 521 more weak pairs and 277 more active first choices in the whole-role setting. Recall rose from .781124 to .805907. Within the mixed-sign subset, MAP gained .034519 [.009016, .060023].

Averaging the three marginal contributions over all six introduction orders gives the [following decomposition](peer/components.tsv). The contribution from the receiving model was .002590, from the contact learner .001881 and from the sending model .012945. Against an equal-width reassignment the corresponding contributions were .002270, −.000164 and .011945. Indeed the correctly aligned molecular messages scored .692971 with a reassigned contact model. The strongest argument for receptor identity concerns the molecular predictions carried by the peer. Hold the contact route fixed when testing more elaborate molecular models.

## Retrieval and measured weak interactions

The [first](response/summary.tsv) and [second](functional/summary.tsv) response studies add six models per role for each of 15 molecular information sets. The low-weak functional rule kept .641678 MAP while returning 13,748 actives and 6,304 weak pairs, compared with 13,799 and 6,634 before response control. This exchanges 51 actives for 330 fewer weak suggestions. A stronger odds rule produced .638059, 13,511 actives and 5,821 weak pairs. Both improve active recovery over the direct model. The odds rule also returns 436 fewer weak pairs than direct.

[Admission on the original fixed benchmark](admission/summary.tsv) was a separate exercise. Its Independent and Joint rows apply changes to two earlier incumbents and preserve 3,533 fixed answers. The raw later-bank rows above have no such carry-forward. The small upper values of .776935 and .822233 in this admission experiment do not account for the large biological gain on the controlled branch.

[Study code, input requirements and checks](../../studies/biology/README.md) · [Full peer contrasts](peer/paired.tsv) · [Role results](peer/roles.tsv) · [Subgroups](peer/subgroups.tsv)

## Sending response-aware messages

The [conditional transport experiment](conditional/summary.tsv) tested 373 orders per layout. It reproduced all shared molecular baselines and their applicable contact controls before varying the messages. The table uses the complete role libraries. First and tenth position columns count measured pairs over all 18,323 queries.

| Molecular evidence and response rule | MAP@10 | Recall@10 | Active at 1 | Weak at 1 | Active at 10 | Weak at 10 | Preference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chemistry, original | .675107 | .781124 | 9,229 | 1,534 | 13,904 | 6,724 | .754890 |
| Chemistry, log odds | .678218 | .783344 | 9,342 | 1,371 | 13,909 | 6,137 | .791900 |
| Functional, original | .697337 | .816436 | 9,578 | 1,498 | 14,505 | 7,122 | .798440 |
| Functional, log odds | .696140 | .810975 | 9,638 | 1,380 | 14,407 | 6,682 | .811485 |
| Functional, expected yield | .688477 | .799336 | 9,573 | 1,368 | 14,150 | 5,706 | .790226 |
| Annotation, log odds on sender alone | .698367 | .808258 | 9,674 | 1,359 | 14,380 | 6,766 | .810017 |

The two questions have different answers.

1. **Can the combined system recover more actives without increasing weak returns over the original chemical control?** The functional log-odds policy gained .021032 [.003438, .038627] in MAP, 503 actives and 409 active leaders. It returned 42 fewer weak pairs. The paired weak-count interval includes zero. Expected yield traded away some early retrieval, preserving 246 additional actives while returning 1,018 fewer weak pairs. Its weak difference per query was −.055559 [−.090318, −.020799]. These estimates describe different screening trade-offs.
2. **How much did alignment add once both sides used the same response rule?** Against log-odds chemistry, the functional version increased MAP by .017922 [.010006, .025837], recall by .027630 and active count by 498. It also returned 545 more weak pairs. Against a reassignment with the same rule, its MAP gain was .016288 [.007279, .025297]. The analogous expected-yield contrast against chemistry gained .019530 [.010180, .028881] and 463 actives, with 374 more weak pairs.

Against original chemistry, the functional log-odds comparison gained .048360 [.011123, .085596] in MAP on 6,119 mixed-sign queries. Three of four omitted roles improved. One fell by .002611. The five layout gains ranged from .019254 to .024542. The highest whole-role score used annotation with an unchanged receiver and response-aware senders. That configuration was selected from this search. None of these panels is an independent confirmation.

[Full contrasts](conditional/contrasts.tsv) · [Role variation](conditional/roles.tsv) · [Query subsets](conditional/subgroups.tsv) · [Diagnostic plan](../../studies/biology/CONDITIONAL.md)

## Blocked protein reassignments

The [520-fit follow-up](blocks/README.md) kept assay support and family composition intact. Functional assignment gained .010944 MAP@10 in Independent Prediction and .017566 in Joint Prediction over the within-family, within-support control. All 32 refits per contrast fell below aligned MAP. The trade-off in measured weak pairs at ten persisted.

## Direct competition for admission

In the [240 additional refits](competition/README.md), five biological views gained .026396 Joint MAP over chemistry and .024203 over equal-capacity reassignment. The gain survived all five library layouts. With functional and annotation views and protein-informed contacts, assigning extra cost to measured weak rivals recovered 36 more active pairs while avoiding 240 weak returns relative to equal-cost competition.

## Replacing existing nominees

The [34-candidate study](exchange/README.md) makes 618 additional measured active pairs accessible in Independent Prediction and 421 in Joint Prediction. The selected policies gain only one net active pair in either mode. A more conservative Joint weak veto removes 74 net weak returns without changing the number of active pairs, with uncertainty spanning zero.
