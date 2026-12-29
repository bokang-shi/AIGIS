# Can response evidence improve ranking without losing AUROC?

**The specified correction improved both BindingDB conditional point estimates in five of six allocations each, but lost AUROC in five.** BioSNAP shows a clearer effect of matching historical responses to the right partners. Within compounds, the standalone response model reaches .779918 against .756931 for the mean score from two reassignments. The same neural reference already reaches .821624.

**Two other findings merit a fresh test.** On BindingDB, adding only the boosted response increment to the neural score improves all four rectangle averages by small amounts. The exposure model gives a larger gain in within-protein discrimination when predictions are averaged before scoring. Neither finding identifies the individual response assignments as the source of the gain.

[Fixed design](../../../../studies/km_graph/exact/nest/NEST.md) · [Replay](../../../../studies/km_graph/exact/nest/README.md) · [Earlier rank transfers](../votes/README.md)

## What changed

BindingDB contains 14,928 measured development pairs, including 5,640 active pairs. BioSNAP contains 9,766 development pairs, including 5,001 reported associations. A BioSNAP comparison is against a sampled non-report. It cannot establish discrimination against a measured weak response.

Each of six allocations partitions both entity types into four groups. The receiving group on each axis is excluded from the historical data before learning features or weights. Inside the nine remaining rectangles we repeat both omissions to construct a training example for every historical pair. A linear model and a small boosted model learn separately from those examples. We average their outputs. For the main test we give the difference between the full response model and its history control one quarter of the weight of the fixed neural score. The design tests whether signed partner responses help after including historical coverage and donor response frequencies as predictors. Those features are proxies for what gets assayed. They cannot remove all reporting bias. Every fitted model still uses true historical outcomes.

The criterion chosen after the earlier study was a higher BindingDB within-protein score and no loss of mean rectangle AUROC. Within-drug concordance measures how well the model orders different candidate targets of the same compound. Within-protein concordance compares compounds for the same target. Each gives equal weight to mixed entities within its rectangle. AUROC is the fraction of positive–other comparisons ordered correctly with half credit for ties. Average precision (AP) measures concentration of positives at the top. The benchmark averages scores over 96 receiving rectangles in each panel.

## Does the correction help the neural model?

All rows below use the Phase XX reference. The earlier protein-support control reproduces the historical fixed correction. The rows after it add one quarter of the named learned score or difference. All changes in this document are calculated before rounding.

| Panel | Approach | AUROC | AP | Within drug | Within protein |
|---|---|---:|---:|---:|---:|
| BindingDB | Phase XX | 0.712380 | 0.584716 | 0.659506 | 0.564520 |
| BindingDB | Earlier protein support | 0.712535 | 0.584736 | 0.659925 | 0.564731 |
| BindingDB | Learned protein support | 0.712568 | 0.584572 | 0.658818 | 0.564936 |
| BindingDB | Exposure | 0.712986 | 0.585481 | 0.658274 | 0.566666 |
| BindingDB | Exposure + history | 0.712527 | 0.584845 | 0.658131 | 0.566684 |
| BindingDB | History + ordinal | 0.712414 | 0.584697 | 0.657225 | 0.566422 |
| BindingDB | Full response | 0.712425 | 0.584821 | 0.658973 | 0.566228 |
| BindingDB | Reassigned response | 0.712587 | 0.584936 | 0.658583 | 0.567065 |
| BindingDB | Response minus history | 0.712215 | 0.584556 | 0.660014 | 0.565012 |
| BioSNAP | Phase XX | 0.846976 | 0.858329 | 0.821624 | 0.753632 |
| BioSNAP | Earlier protein support | 0.846962 | 0.858316 | 0.821295 | 0.753645 |
| BioSNAP | Learned protein support | 0.846846 | 0.858206 | 0.820580 | 0.753519 |
| BioSNAP | Exposure | 0.846925 | 0.858286 | 0.820888 | 0.753927 |
| BioSNAP | Exposure + history | 0.846904 | 0.858268 | 0.821059 | 0.753731 |
| BioSNAP | History + ordinal | 0.846886 | 0.858241 | 0.821484 | 0.753649 |
| BioSNAP | Full response | 0.846897 | 0.858257 | 0.821329 | 0.753788 |
| BioSNAP | Reassigned response | 0.846903 | 0.858271 | 0.821348 | 0.754149 |
| BioSNAP | Response minus history | 0.846953 | 0.858298 | 0.821742 | 0.753617 |

### Main correction versus the unchanged neural score

| Panel | Metric | Change and paired 95% interval | Positive per six | Drug groups | Protein groups | Whole panel |
|---|---|---:|---:|---:|---:|---:|
| BindingDB | AUROC | -0.000165 [-0.000432, +0.000103] | 1/6 | 10/24 | 13/24 | -0.000135 |
| BindingDB | AP | -0.000159 [-0.000489, +0.000170] | 2/6 | 11/24 | 10/24 | -0.000039 |
| BindingDB | Within drug | +0.000507 [-0.001549, +0.002564] | 5/6 | 16/24 | 16/24 | -0.000470 |
| BindingDB | Within protein | +0.000492 [-0.001259, +0.002243] | 5/6 | 14/24 | 13/24 | +0.002196 |
| BindingDB | By drug, pair-weighted | +0.001121 [-0.001338, +0.003579] | 5/6 | 16/24 | 17/24 | -0.000558 |
| BindingDB | By protein, pair-weighted | +0.000095 [-0.000937, +0.001127] | 3/6 | 11/24 | 14/24 | +0.000014 |
| BioSNAP | AUROC | -0.000023 [-0.000068, +0.000022] | 2/6 | 10/24 | 8/24 | -0.000002 |
| BioSNAP | AP | -0.000031 [-0.000076, +0.000014] | 1/6 | 8/24 | 7/24 | -0.000009 |
| BioSNAP | Within drug | +0.000118 [-0.000872, +0.001108] | 3/6 | 4/24 | 4/24 | +0.000027 |
| BioSNAP | Within protein | -0.000015 [-0.000530, +0.000499] | 3/6 | 8/24 | 8/24 | +0.000172 |
| BioSNAP | By drug, pair-weighted | +0.000017 [-0.001054, +0.001088] | 3/6 | 4/24 | 4/24 | -0.000218 |
| BioSNAP | By protein, pair-weighted | +0.000053 [-0.000764, +0.000870] | 4/6 | 8/24 | 9/24 | +0.000108 |

Pair-weighted scores give equal weight to every positive–other comparison within its rectangle. The allocation and group counts give the number of positive shifts among six assignments and among 24 omitted groups along each axis. These groups recur and are dependent. Whole-panel differences first average the six omitted forecasts per record and then pool the entire table, changing the weighting and comparisons.

For the specified BindingDB correction the changes are small and the nominal intervals all include zero. The role of score comparability is visible in the within-drug result. It improves on the original metric but declines after averaging forecasts. The same panels informed earlier design choices, so the counts cannot establish generalisation to new data. Of the 39 new correction policies, 22 give a positive BindingDB AUROC difference. None does so on BioSNAP.

### Does the earlier protein-support advantage survive learning?

The paired estimates below compare the learned protein-support correction directly against the earlier fixed correction on identical records. The four inputs are local and broad proximity to historical observations, each computed under two geometries. The earlier rule subtracted broad from local proximity and averaged the two contrasts. The new rule learns a score from all four coordinates, allowing a broader offset and a different scale.

| Panel | AUROC | AP | Within drug | Within protein |
|---|---:|---:|---:|---:|
| BindingDB | +0.000033 [-0.000376, +0.000442] | -0.000164 [-0.000649, +0.000321] | -0.001107 [-0.002198, -0.000015] | +0.000205 [-0.001588, +0.001997] |
| BioSNAP | -0.000116 [-0.000211, -0.000021] | -0.000110 [-0.000191, -0.000029] | -0.000716 [-0.001745, +0.000314] | -0.000126 [-0.001171, +0.000918] |

The learned protein calibration reaches .712568 BindingDB AUROC against .712535 with the earlier rule. This leaves a +.000033 difference with considerable uncertainty. The earlier advantage over Phase XX no longer extends to AP and within-drug ordering. This experiment offers little reason to replace the simple fixed correction. On BioSNAP the learned correction also trails the earlier one in all four columns.

### Which component moves the neural score?

The first two rows for each panel keep just one learner for the response minus history increment. The next two separate rank information from the shape of positive and comparison-class neighbourhoods. The last row subtracts the mean of two within-donor reassignments. Each row gives the change against the fixed Phase XX reference. Score changes add linearly before ranking. Changes in concordance need not add.

| Panel | Secondary correction | AUROC | AP | Within drug | Within protein |
|---|---|---:|---:|---:|---:|
| BindingDB | Linear only | -0.000415 | -0.000233 | +0.000009 | +0.000260 |
| BindingDB | Boosted only | +0.000041 | +0.000001 | +0.000145 | +0.001919 |
| BindingDB | Ordinal minus history | -0.000154 | -0.000203 | +0.000828 | -0.000072 |
| BindingDB | Response minus ordinal | -0.000026 | -0.000018 | +0.001001 | +0.000051 |
| BindingDB | Response minus reassignment | -0.000200 | -0.000267 | +0.000185 | +0.000775 |
| BioSNAP | Linear only | -0.000014 | -0.000021 | +0.000028 | -0.000117 |
| BioSNAP | Boosted only | -0.000039 | -0.000044 | -0.000706 | +0.000087 |
| BioSNAP | Ordinal minus history | -0.000027 | -0.000043 | -0.000198 | -0.000036 |
| BioSNAP | Response minus ordinal | -0.000006 | +0.000005 | +0.000056 | +0.000095 |
| BioSNAP | Response minus reassignment | -0.000009 | -0.000021 | +0.000160 | -0.000088 |

The boosted-only response increment reaches .712421 on BindingDB. It raises AUROC by .000041 [−.000175, +.000257] and within-protein ordering by .001919 [+.000478, +.003360], both positive in five of six allocations. Its AP shift is only +.000001. The comparison-weighted within-protein shift is +.000302 [−.000830, +.001433]. The boosted-only response minus reassignment correction improves within-protein ordering in all six allocations, at +.001226 [−.000040, +.002491]. The latter tests whether the response was attached to the right partner. Its interval includes zero. One boosted correction made with reassigned labels also improves all four rectangle point estimates.

### Sensitivity to averaging six forecasts before evaluation

This separate comparison averages the six omitted forecasts per record before calculating the same measures over the complete panel. It introduces comparisons between different omitted blocks, enlarges the pool of partners for many entities and gives a different weight to each comparison. These scores are not interchangeable with the historical benchmark. The following policies were selected for inspection after seeing the BindingDB results.

| Panel | Correction | AUROC | AP | Within drug | Within protein | Protein change [95% interval] | Pair-weighted change |
|---|---|---:|---:|---:|---:|---:|---:|
| BindingDB | None | 0.768491 | 0.617307 | 0.670419 | 0.553257 | Reference | Reference |
| BindingDB | Linear exposure | 0.769055 | 0.618671 | 0.671143 | 0.571311 | +0.018055 [+0.002928, +0.033182] | +0.002148 |
| BindingDB | Both exposure learners | 0.768728 | 0.617793 | 0.671376 | 0.563742 | +0.010485 [+0.000128, +0.020843] | +0.001970 |
| BindingDB | Reassigned responses | 0.768558 | 0.617419 | 0.671654 | 0.566124 | +0.012867 [+0.002690, +0.023044] | +0.002077 |
| BindingDB | Boosted response increment | 0.768489 | 0.617378 | 0.670722 | 0.554528 | +0.001271 [-0.002947, +0.005489] | -0.000500 |
| BioSNAP | None | 0.865270 | 0.886209 | 0.829655 | 0.754706 | Reference | Reference |
| BioSNAP | Linear exposure | 0.865125 | 0.886115 | 0.830715 | 0.755111 | +0.000405 [-0.000883, +0.001692] | -0.000486 |
| BioSNAP | Both exposure learners | 0.865166 | 0.886139 | 0.830098 | 0.754999 | +0.000293 [-0.000871, +0.001457] | -0.000432 |
| BioSNAP | Reassigned responses | 0.865130 | 0.886126 | 0.830284 | 0.755059 | +0.000352 [-0.000794, +0.001498] | -0.000270 |
| BioSNAP | Boosted response increment | 0.865260 | 0.886197 | 0.829476 | 0.754688 | -0.000019 [-0.000510, +0.000473] | +0.000108 |

The BindingDB linear exposure policy increases all four whole-panel point estimates. Its within-protein change is much smaller when weighted by pair count. On the original rectangle metric it reaches .713465 AUROC, a change of +.001086 [−.000299, +.002471], with a −.001828 shift within drugs. A policy using reassigned responses also gains on the whole-panel metric. The improvement therefore motivates a test of observation patterns, independently of the interpretation of actual responses.

## Can a model use the response information on its own?

The following models use no neural predictions. Exposure covers similarity and the extent of the historical panels. History adds the donor response frequencies and mixed-panel availability. Ordinal adds fractional response ranks. Full response also uses similarity to measurements in each response class. Reassignment keeps panel counts but permutes the partner attached to the response within each donor direction.

| Panel | Approach | AUROC | AP | Within drug | Within protein |
|---|---|---:|---:|---:|---:|
| BindingDB | Learned protein support | 0.598518 | 0.479255 | 0.588070 | 0.520172 |
| BindingDB | Exposure | 0.610221 | 0.502747 | 0.581638 | 0.570803 |
| BindingDB | Exposure + history | 0.594313 | 0.483610 | 0.591461 | 0.564652 |
| BindingDB | History + ordinal | 0.589767 | 0.477047 | 0.596108 | 0.562475 |
| BindingDB | Full response | 0.601669 | 0.491879 | 0.604979 | 0.571614 |
| BindingDB | Reassigned response | 0.599653 | 0.484418 | 0.602694 | 0.562725 |
| BioSNAP | Learned protein support | 0.733160 | 0.748914 | 0.712098 | 0.684401 |
| BioSNAP | Exposure | 0.795363 | 0.810848 | 0.763189 | 0.710294 |
| BioSNAP | Exposure + history | 0.796436 | 0.812336 | 0.760468 | 0.714104 |
| BioSNAP | History + ordinal | 0.801137 | 0.813953 | 0.767911 | 0.725526 |
| BioSNAP | Full response | 0.807885 | 0.819677 | 0.779918 | 0.732151 |
| BioSNAP | Reassigned response | 0.796860 | 0.813063 | 0.756931 | 0.715748 |

### Matched differences between standalone learners

| Panel | Matched change | AUROC | Within drug | Within protein |
|---|---|---:|---:|---:|
| BindingDB | Response − history | +0.007355 [-0.004071, +0.018782] | +0.013518 [-0.006751, +0.033786] | +0.006962 [-0.005062, +0.018987] |
| BindingDB | Ordinal − history | -0.004546 [-0.013335, +0.004244] | +0.004647 [-0.010611, +0.019905] | -0.002176 [-0.010338, +0.005986] |
| BindingDB | Response − reassigned | +0.002015 [-0.009026, +0.013056] | +0.002284 [-0.014808, +0.019377] | +0.008890 [-0.003234, +0.021013] |
| BioSNAP | Response − history | +0.011448 [+0.005147, +0.017750] | +0.019450 [+0.010199, +0.028701] | +0.018048 [+0.008735, +0.027360] |
| BioSNAP | Ordinal − history | +0.004700 [-0.000316, +0.009716] | +0.007443 [-0.000459, +0.015345] | +0.011422 [+0.003916, +0.018929] |
| BioSNAP | Response − reassigned | +0.011025 [+0.004724, +0.017325] | +0.022988 [+0.013520, +0.032455] | +0.016403 [+0.007231, +0.025575] |

On BindingDB, signed responses move all four point estimates above history alone. The full model improves within-drug concordance by +.013518. The corresponding estimate against reassignment is just +.002284. The matched intervals include zero. The observation features alone already exceed the full model on AUROC, despite lower within-drug concordance.

**BioSNAP shows the clearest response effect.** Against reassignment the full model improves within-drug ordering by +.022988, AUROC by +.011025 and AP by +.006614 [+.001321, +.011906]. Within-drug ordering improves in all six allocations, 22 of 24 chemical partitions and 17 of 24 protein partitions. This metric covers 6,642 mixed-compound appearances in the receiving rectangles, with 13,708 report–non-report comparisons. Many chemical entities recur. Averaging six forecasts before scoring gives a within-drug change of +.034280 [+.019779, +.048782]. The result concerns ranking reported associations against sampled non-reports. It cannot establish pharmacological selectivity between two measured interactions.

A separate [sensitivity for 72 raw comparisons](mechanism.tsv) applies a two-sided Bonferroni width covering all 15,552 paired entries printed across both tasks, pooling rules and six metrics, including reciprocal contrasts. The BioSNAP within-drug change against reassignment stays positive on the rectangle metric [+.000495, +.045480]. It is the only one of the 72 raw estimates whose interval excludes zero at this width. This post hoc calculation is conditional on the two reassignments used, the original split design and the learned scores. It offers no protection against methodological choices made before this study.

### Sensitivity when the raw response and history models disagree

For each positive and comparison-class pair in one receiving rectangle, compare which record each raw model scores higher. **Left** denotes the fraction ordered correctly by the response model when the two models disagree. **Right** gives the same fraction for history. **Neural** gives that fraction for the reference on those exact comparisons. The final two columns give accuracy on the complementary strict agreements for the shared choice and neural reference. Comparisons tied by either raw model are excluded from both strata and retained in the coverage denominator. A neural tie earns half credit.

| Panel | Shared identity | Strict split votes | Share of all | Left | Right | Neural | Same choice | Neural if same |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BindingDB | Drug | 2,991 | 19.63% | 0.6028 | 0.3972 | 0.6576 | 0.6353 | 0.7119 |
| BindingDB | Protein | 48,358 | 19.34% | 0.5349 | 0.4651 | 0.5535 | 0.5143 | 0.5556 |
| BindingDB | Neither | 2,990,276 | 15.04% | 0.5194 | 0.4806 | 0.7114 | 0.6182 | 0.7394 |
| BioSNAP | Drug | 1,179 | 8.60% | 0.5768 | 0.4232 | 0.7057 | 0.8331 | 0.8586 |
| BioSNAP | Protein | 2,962 | 10.33% | 0.5773 | 0.4227 | 0.6526 | 0.7672 | 0.7899 |
| BioSNAP | Neither | 683,492 | 7.42% | 0.5661 | 0.4339 | 0.7280 | 0.8327 | 0.8630 |

When the two models disagree, the response model makes the better choice more than half the time for each type of comparison in both tasks. The neural score does better still. For instance on the 2,991 disputed same-compound BindingDB comparisons, the response model orders 60.28% correctly and the neural reference orders 65.76% correctly. A simple rule to prefer the response model on disputed pairs would therefore be hard to justify.

These counts reuse records across allocations and across comparisons. They diagnose what changed and do not define independent observations or a selection rule. The separate [aggregate sensitivity](agreement.tsv) also covers ordinal versus history and response versus reassignment.

## Where does the main change in AUROC come from?

| Panel | Shared identity | Comparisons | Corrected | Lost | AUROC contribution |
|---|---|---:|---:|---:|---:|
| BindingDB | Drug | 15,236 | 48.0 | 34.0 | +0.0000006 |
| BindingDB | Protein | 250,081 | 769.0 | 762.0 | -0.0000012 |
| BindingDB | Neither | 19,885,177 | 41,059.0 | 43,872.0 | -0.0001641 |
| BioSNAP | Drug | 13,708 | 5.0 | 4.0 | -0.0000001 |
| BioSNAP | Protein | 28,677 | 15.0 | 16.0 | +0.0000002 |
| BioSNAP | Neither | 9,213,603 | 2,845.0 | 3,139.0 | -0.0000226 |

A correction or loss is a change in pair order relative to the neural score, with half credit at a tie. Counts include repeated appearances. The final column divides net corrections by the total comparison count in each receiving rectangle before averaging. Its three entries per panel sum to the main AUROC change before rounding.

The main BindingDB correction recovers a net 14 comparisons within drugs and seven within proteins, but loses 2,813 comparisons sharing neither endpoint. The latter dominate AUROC. The raw seven-comparison recovery can coexist with a negative mean AUROC contribution because rectangle sizes differ. The BioSNAP correction similarly loses 294 comparisons sharing neither partner.

Keep the [cross-source studies](../../../crossed/PERMUTATIONS.md) distinct. The .714970 BindingDB and .848675 BioSNAP policies use additional supervision. Here the proposed learners use only the task’s own training records. Reserve the boosted response correction and the linear exposure control for an untouched comparison with a single, fixed definition of the ordering task. Do not alter the released predictor on these results.

## Scope and recovery

Each of 192 outer intersections has nine calibration blocks with fresh omissions on both axes, seven feature interventions and two learner families. That gives 1,728 inner histories and 2,688 fitted models, totalling 74,964,212 bytes in persistent protected storage. The independent reader recreated every inner and outer feature digest, restored each fitted model and verified each issued score. The earlier neural scores enter only at the final correction step.

The 95% intervals use paired chemical and protein cluster influences on identical omitted records, combined across overlapping assignments. They are nominal and conditional on the fitted forecasts. They do not measure uncertainty from refitting the models. Among the 504 [correction comparisons](corrections.tsv), 0 have positive lower bounds after the wider within-study Bonferroni sensitivity. That calculation does not include prior exploratory model selection, the raw mechanism comparisons or an independent benchmark.

[BindingDB paired table](bindingdb/comparisons.tsv) · [BioSNAP paired table](biosnap/comparisons.tsv) · [Paired decision counts](agreement.tsv) · [Checksums](manifest.json)
