# Recovering additional targets from weak history

[Use the workspace](../additional-targets.md) · [Architecture](../architecture.md) · [Earlier Established study](additional-targets.md)

AIGIS 1.2.1 separates evidence that a target has been recorded from evidence that its measured potency qualifies. A previously recorded protein stays excluded from additional predictions even when its potency is unresolved. The threshold remains 1 µM. This analysis used development records only.

## Aspirin as a worked example

The ChEMBL 34 trace for CHEMBL25 starts with 4,005 activity records, including 432 human protein rows before assay review. Multiple observations can describe the same protein. The combined history excludes **160 proteins**. The previous interface grouped the PTGS1 conflict with 157 other unresolved proteins.

| Evidence | Decision in 1.2.1 |
| --- | --- |
| PTGS1, Ki of 62 µM | The [2013 methods](https://real.mtak.hu/10027/1/1%20proof.pdf#page=9) identify [kit 560131](https://www.caymanchem.com/product/560131), which uses ovine COX-1. Withhold from human scoring. |
| PTGS1, IC50 of 350 nM | The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8155275/) and [supplement](https://doi.org/10.1021/acsmedchemlett.1c00065.s001) do not establish direct human attribution. Withhold the result. |
| PTGS2, IC50 of 2.4 µM | [Table 1, footnote g](https://doi.org/10.1016/j.bmc.2009.05.046) assigns this comparator to ovine COX-2. Withhold that observation only. Five eligible weak measurements remain. |
| ChEMBL mechanism 1187 | The COX family annotation supplies context. A family assignment cannot supply either protein with a potency value. See [platelet COX-1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4250103/) and [COX-2](https://pubmed.ncbi.nlm.nih.gov/8175750/) for mechanistic context. |

The revised history has **0 qualifying active, 2 weak (PTGS2 and EGFR), 1 withheld (PTGS1) and 157 unresolved**. Both COX proteins remain excluded. Ten Reviewed suggestions had chemical support, six shared with Established. All ten were within the Established catalogue. They are hypotheses.

## Who gains a prediction?

A matching active retains the existing Reviewed model. A matching weak observation and no active anywhere in the identity group allow a chemistry ranking. Two lists of 256 neighbours contribute positive and weak evidence. The query group cannot contribute. Exclusions apply before selection and unsupported positions stay empty. Joint Prediction with measurements still needs matching historical Established actives.

Among 1,282 resolvable ChEMBL 34 parents with maximum phase 4, including withdrawn products, 554 had a qualifying active, 285 had only qualifying weak evidence and 443 had neither. Reviewed coverage rose from 554 to 830 (43.2% to 64.7%). Of 276 new lists, 269 had ten entries and 55 included a protein outside Established (69 of 2,722 positions). Established already served 273 of the 276. Coverage across either catalogue rose from 827 to 830.

## Recovery in later measurements

Six disjoint follow-up windows used 2010, 2013, 2016, 2019, 2021 and 2023 as history cutoffs. Each follow-up continued through the next cutoff, with the last ending in 2025. The primary analysis used publication dates. Later measurements had to match the exact parent. The same parent can occur in several windows.

There were 1,994 episodes across 1,851 parents. Ranking metrics average over 688 episodes with a later active. Counts cover all episodes and give the number of 870 active and 3,894 weak pairs returned within ten. Missing measurements have no assigned sign.

| Ranking | MAP@10 | Hit@1 | Recall@10 | Active | Weak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.00587 | 0.1% | 3.2% | 33 | 114 |
| Permuted query | 0.00962 | 0.1% | 3.5% | 41 | 76 |
| Nearest active | 0.27519 | 23.8% | 37.3% | 328 | 492 |
| Reviewed chemistry | 0.27523 | 25.0% | 36.1% | 320 | 479 |

With 4,000 paired bootstrap draws across 312 study clusters, the MAP difference was +0.26936 against popularity (95% interval +0.17415 to +0.38624) and +0.00004 against nearest active (−0.02942 to +0.02966). Requiring earlier records to be available by the cutoff gave 0.2325 MAP@10 over 432 positive episodes. In the approved subset, 25 of 110 episodes had later actives. MAP@10 was 0.080 and six of 41 active pairs were recovered.

Only one of 25 later active pairs outside Established was recovered across the primary analysis. In a separate comparison with shared candidate masks and outcomes, 371 of 1,128 journal episodes had later actives. Chemistry scored 0.2469 against 0.2620 for Established (difference −0.0151, 95% interval −0.0331 to +0.0023). Chemistry found 13 actives missed by Established and missed 32 found by Established. Their historical donor sources differed. This supports keeping both lists available. Superiority over Established or nearest active remains unproven.

## Regression check

On a 16-input panel, all 150 Overall and 60 previously available Reviewed positions matched. Established retained all list members and 126 of 130 positions. Captopril exchanged ranks 3 and 4, and 8 and 9. None of the 255 checked additional predictions returned an excluded protein. The [earlier ChEMBL 36 comparison](additional-targets.md) evaluated a separate 1.2.0 method and population.
