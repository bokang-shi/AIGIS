# Applying the historical set model to an existing list

Use this as an **AIGIS Joint extension to molecular predictions**, including those supplied by other systems. It can use a list of ten without access to the source model's scores. The strongest case was PPB4 maximum on large libraries. On the flagship AIGIS development comparison, retain the protected adaptive method.

## Matched Original comparison

All forecasts cover the same 18,322 Original later molecules, 2,117 eligible targets and ten slots. There are 14,631 positive queries and 6,119 queries with both measured signs. One missing public prediction and the identity alert are excluded. Each of four omitted roles supplies one whole collection. Values are MAP@10. The columns with library processing are our additions to the archived molecular outputs. Training resources differ between the systems.

| Molecular source | Molecular | Simple rank vote | Weighted ranks | Weighted full scores | Neural set | Set minus molecular, grouped 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| PPB4 maximum | .415930 | .489246 | .506178 | .512703 | **.521200** | +.105270 [.083348, .127192] |
| PPB3 mean | .400924 | .450355 | .463420 | .479153 | **.483946** | +.083022 [.064166, .101877] |
| ConPLex | .026078 | .033604 | .034663 | .036511 | .038098 | +.012020 [−.003910, .027951] |

The learned chemistry weights in the two middle comparisons used twelve different neighbouring molecules and were fitted outside the receiver's role. The set model can use up to 24. This estimates what a recipient gains from a complete method. Isolating the effect of attention requires matched inputs and controls.

- PPB4 gained 1,494 active and 291 measured weak first choices. Across ten positions, 1,569 new active pairs replaced 102 previously recovered actives, retaining 9,743 of 9,845. It also gained 1,047 measured weak pairs and dropped 93. The improvement over weighted ranks was +.015022 [.005879, .024166]. Relative to weighted full scores, the difference was +.008497 [−.000490, .017484], with **236 fewer active and 143 more weak pairs** in ten.
- PPB3 gained 1,114 active and 292 weak first choices. The ten gained 1,383 active and lost 87, with 908 new and 117 displaced weak pairs. The difference from weighted ranks was +.020526 [.013190, .027863]. Relative to weighted full scores, +.004793 [−.002386, .011971] remains inconclusive.
- The historical AIGIS molecular, set and adaptive values were .761512, .800828 and .813432. Set minus adaptive was −.012604 [−.023094, −.002114]. Historical AIGIS inputs inherit previous all-development calibration.

Removing 125 archived identity matches **from scoring only** left 18,197 queries and 14,545 positives. PPB4 moved from .413610 to .519102, PPB3 from .399932 to .482934 and ConPLex from .026164 to .038255. The unlabelled supplies remained fixed for this sensitivity.

| Supplied collection | PPB4 set | PPB4 full-score weights | PPB3 set | PPB3 full-score weights |
|---|---:|---:|---:|---:|
| Whole roles | .521200 | .512703 | .483946 | .479153 |
| Random 96 | .438396 | .442996 | .416174 | .419176 |
| Dispersed 96 | .434766 | .438981 | .415094 | .415950 |
| Close 96 | .482032 | .483207 | .448952 | .449518 |
| Random 512 | .480008 | .481609 | .443787 | .448122 |

The smaller groups reuse the same queries in new collections. Where complete scores are available, the weighted full-score method performed better in every smaller PPB3 and PPB4 configuration. PPB4 set minus that method on random 96 was −.004600 [−.008400, −.000800].

## Training and separate 2023 transfer

The only labels used to train the neural model came from historical 2019–20 and 2021–22 recipients, using molecular lists fitted on prior periods. Each recipient rotates through six possible supplies. The model receives molecular similarity, target ranks and agreement features. Publication, assay results, study identifiers, calendar labels and numeric target IDs are absent from its predictive features. Target identity is used to match proposals. An unreported pair is unobserved for measured response.

For each molecule, search two complementary fingerprint blends for up to twelve distinct neighbours each. Exclude the molecule, its aliases and blocked owners. Consider the input ten and up to sixteen additional nominees. Target-specific attention includes an option to disregard neighbours. A second layer compares competing targets. Three fitted seeds blend the log score of a recorded active with the log score for a report times conditional response, with 60% and 40% weight respectively. At most two additions can enter the ten.

In the **restricted 2023 development library** of 30,006 molecules, 23,221 positive, the series comparison went from .552706 molecular to .583854 with the set model. Its difference from the weighted historical rank learner was +.004812 [.000808, .008817]. The previous stronger benchmark gave .578088, a difference of +.005766 [−.007980, .019512] with 122 more active and 369 more weak first choices. With all historical queries pooled, .579554 versus .578455 added 107 active and 93 weak pairs at ten, while losing 82 active first choices and adding 414 weak first choices. Excluding same-component neighbours reduced the set result to .558626. The exposure-only model reached .582820 on the series experiment and the variant without candidate self-attention .583998. These results offer limited evidence that response learning or target competition explains the gain. Keep this restricted panel separate from the 32,913-query chronology.

## Portable CPU use

The [binding](set_binding.json) identifies eight source files, one signed index and three trained weight files. The caller supplies the private model directory and the eight importable modules. Use NumPy, SciPy and CPU PyTorch with the same chemistry generator as the molecular source. Enable Python assertions, use one thread for numerical parity and retain the full collection as a single call.

```python
from set_live20 import Predictor

model = Predictor(model_directory, "44778bd426e7caaaafcf79bb00fa62218795567cb860f53b8e7ac2656e30ff43")
out = model.predict(order, fp, raw, neutral, clear, eligible=eligible, locked=locked)
ten = out.orders["set"]
```

Supply ten distinct raw target IDs per row, five packed 256-byte fingerprint views per molecule, raw and neutral connectivity keys and a Boolean clearance vector. The caller must determine clearance against applicable historical and development identities first. A blocked alias cannot send or receive. The optional Boolean target mask uses the raw ID axis. The optional lock mask has the same shape as the ten. Ineligible positions and locks stay fixed. With no permitted neighbour the input ranking is unchanged.

An isolated copy of those eight files and four model assets reproduced **3,664,600 of 3,664,600 positions** from the four sources across 598 library assignments. The replay retained the protected alert, verifying 18,323 rows per layout and source without opening outcomes. Scoring then excluded the alert. The aggregate proof digest is `5658d60bf177714f1ee5cc487596bbeea3faa64169ae246c77fa9a1bebcaaebc`. [Public aggregates](extension_evidence.json) contain the `external` and `year2023` sections.
