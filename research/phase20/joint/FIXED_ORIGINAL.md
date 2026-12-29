# Original development results on the fixed catalogue

**Pooled MAP@10 rose from .810010 to .811315 by moving one candidate to first place in 650 later lists.** The other nine retained their order. All ten identities stayed fixed. Across 21,856 molecules, this recovered 41 additional active first choices and added five measured weak first choices. The 2,117-target catalogue, historical evidence cutoffs and ten-target budget stayed the same.

| Development scope | Molecules | Positive | Before | After | Active / weak first, after | Active / weak in ten, both |
|---|---:|---:|---:|---:|---:|---:|
| Earlier, unchanged | 3,532 | 3,532 | .802608 | .802608 | 2,756 / 24 | 4,297 / 337 |
| Later | 18,324 | 14,632 | .811797 | .813417 | 11,586 / 1,623 | 15,925 / 8,206 |
| **Pooled** | **21,856** | **18,164** | **.810010** | **.811315** | **14,342 / 1,647** | **20,222 / 8,543** |

MAP averages over positive molecules. Counts use all rows, with historical identity alerts retained on their protected forecasts. Unreported pairs have unknown responses. Measured active-versus-weak preference on the 6,481 mixed queries moved from .875774 to .876623. The later MAP difference was +.001620, with linked-group 95% interval [−.000008, +.003249]. Of 1,050 positive groups, 26 improved and 19 worsened. Omitting the three most helpful groups left +.000481. Earlier global tuning and subsequent comparison of variants make this an exploratory development result.

## What to do with a smaller collection

The protected rule promotes an eligible challenger already in the ten if either of two pooled contrasts favours it. One compares combined biological and assay evidence against reassigned biological evidence, and the other compares biological evidence against coverage. The adaptive rule uses this protected policy if at least half of the distinct eligible molecules have a neighbour with similarity at least .40. Otherwise it uses a simple fourfold rank vote. Aliases count once. A singleton keeps the molecular order.

| Later supply | Dense / total libraries | Protected | Fourfold vote | Adaptive |
|---|---:|---:|---:|---:|
| Full omitted roles | 4 / 4 | .813417 | .790635 | **.813417** |
| Random 32 | 2 / 552 | .760863 | .770520 | .770473 |
| Random 96 | 6 / 186 | .771229 | .778077 | .777983 |
| Random 192 | 73 / 94 | .780397 | .779501 | .780667 |
| Random 512 | 36 / 36 | .794610 | .785883 | .794610 |
| Dispersed 96 | 1 / 186 | .769074 | .778188 | .778157 |
| Chemically close 96 | 186 / 186 | .788771 | .782599 | .788771 |

Smaller supplies reuse the 14,632 positive queries and omit one weak-only molecule lacking a comparison forecast. Each library was processed separately within its assigned role. These are repeated conditions on the same outcomes. For random 96, adaptive minus protected was +.006753 [−.001400, +.014907], falling to −.001034 when groups receive equal weight. The matched external comparison additionally excludes the protected alert, leaving 18,322 queries and a full adaptive value of .813432. A separate raw-input experiment excludes all 15 alerts, yielding 21,841 across both periods. Its 18,323 later rows differ from the smaller-library roster here.

[Aggregate evidence](extension_evidence.json) contains the corresponding `fixed` tables and paired estimates. The release keeps the adaptive choice. The fixed comparison changes only the protected first choice on the complete later libraries.
