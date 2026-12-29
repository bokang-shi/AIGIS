# What drives precision on unseen proteins?

On the public BioSNAP held-protein split, a fixed screening budget favours AIGIS over Komet. The comparison at independently chosen classification thresholds is less certain. The best ranking and the most selective threshold policy come from different models.

The 5,340 scored pairs contain 2,578 interaction reports and 2,762 sampled non-reports involving 436 training-unseen proteins. Non-reports cannot establish weak binding. The 2,768 validation pairs include 2,767 with a protein seen in training. Maximising validation Matthews correlation therefore selects a threshold in a different protein regime.

## Classification evidence

Each row maximises its own Matthews correlation on official validation. True positives are documented associations. The call denominator is the number selected by that model. A–I are local experiment identifiers.

| Model | Reports / calls | Precision | Recall | MCC |
| --- | ---: | ---: | ---: | ---: |
| Komet, three starts | 1,540 / 1,629 | .9454 | .5974 | .6133 |
| ConPLex | 1,758 / 2,024 | .8686 | .6819 | .6032 |
| Original AIGIS comparison | 1,973 / 2,148 | .9185 | .7653 | .7153 |
| Historical relation, three starts | 1,937 / 2,094 | .9250 | .7514 | .7108 |
| Prior three-start relation mixture | 2,070 / 2,303 | .8988 | .8029 | .7250 |
| Prior five-start relation mixture | 2,071 / 2,305 | .8985 | .8033 | .7250 |
| A, support average | 2,045 / 2,255 | .9069 | .7933 | .7256 |
| D, conservative eligible models | 1,790 / 1,872 | .9562 | .6943 | .6961 |
| E, three matched reference groups | 2,050 / 2,317 | .8848 | .7952 | .7043 |
| G, D with bounded recovery | 1,839 / 1,930 | .9528 | .7133 | .7077 |
| H, six nested references | 1,799 / 1,954 | .9207 | .6978 | .6657 |
| H, reciprocal six references | 1,795 / 1,905 | .9423 | .6963 | .6848 |

D recovers 250 further reports and returns seven fewer sampled non-reports than Komet. Its paired precision change is +1.08 percentage points, with a 95% cluster interval from −0.63 to +2.80. The recall change is +9.70 points [6.15, 13.25]. Reselecting validation thresholds in 4,096 paired product-bootstrap samples expands the precision range to −6.27 to +4.16 points, with a positive estimate in 54.7% of draws. The recall range stays positive [4.34, 24.33] points.

D discounts disagreement across eligible protein-omission fits. Nearly every validation pair has a single eligible model bank, whereas all scored pairs have six. The dispersion discount can therefore alter how many calls a threshold makes. The apparent precision advantage decreases in E and H, which match the number of banks available on the two panels. H also uses smaller training references, so the mechanism cannot be isolated by this result alone. Two pseudo-test assignments across 19,375 training pairs show the same trade-off. Compared with estimating dispersion from seeds alone, D gains 1.32 and 1.91 precision points but loses 4.65 and 4.42 recall points, with 33 and 39 fewer reports at equal effort.

## Follow-up yield and early ranking

At a common 1,629 follow-ups, A’s support average retrieves 1,594 reports and 35 sampled non-reports. Komet retrieves 1,540 and 89. That is 54 additional reports [7.4, 134.5], +3.31 precision points [0.45, 8.26] and 60.7% fewer sampled non-reports. The workload is Komet’s observed number of calls. Its retrospectively defined budget is held fixed across scores. At A’s own validation threshold, precision is only .9069. Two Phase XX mixtures already recover 1,590 reports at this workload. The four additional reports over either are uncertain.

Across the first 5% of sampled-class selection, mean recall is .6538 for A and .5407 for Komet, a difference of +.1131 [.0629, .1630]. The earlier relation mixture gives about .6441. The screening result is stronger against Komet than against historical AIGIS. The figure and its data describe this distinction.

In the 1,575 pairs with a prior positive ligand report and a strong training-protein alignment, G and Komet each call 876 pairs. They recover 858 versus 832 reports and select 18 versus 44 sampled non-reports. The precision difference is +2.97 percentage points [0.72, 6.41] with frozen thresholds, and [−0.86, 7.02] points when validation thresholds are reselected. This is an exploratory subgroup. Its equal call counts occur naturally.

## Do aligned protein descriptors carry signal?

Experiment I compares the same three starts, tree settings and chemistry/history fields across a set of matched receptor channels. The query protein’s records are removed before estimating similarity-weighted support from either the same ligand or neighbouring ligands. The full-reference scores use 180 trees per fit. Only chemical structure, the historical pair resource and its associated descriptors are used.

| Receptor evidence included | AUROC | Average precision | Within ligand | Within protein |
| --- | ---: | ---: | ---: | ---: |
| None, chemistry and ligand history | .7588 | .7394 | .5052 | .8129 |
| Reassigned matched-frequency descriptors | .8473 | .8504 | .7208 | .8516 |
| Same ligand only | .8746 | .8869 | .7192 | .8900 |
| Distinct neighbours only | .9183 | .9211 | .8572 | .8898 |
| Same ligand and distinct neighbours | .9310 | .9377 | .8729 | .9127 |

Within-ligand values are macro ordering rates for 770 molecular connectivity groups containing both classes. Within-protein rates cover 422 mixed proteins. Restricting the former to 768 exact ligand identifiers gives .5000 for chemistry alone, .7205 for reassignment and .8718 for aligned evidence. Different molecule identifiers can share a connectivity group.

Aligned support adds .1722 AUROC [.1294, .2150] versus chemistry/history alone and .0837 [.0572, .1103] versus reassignment. The latter comparison also gains .0873 average precision [.0495, .1252] and .1522 within-ligand ordering [.1198, .1846]. Both sources of transferable evidence matter. Combining them gains .0128 AUROC [.0080, .0175] over neighbours alone and .0564 [.0321, .0808] over same-ligand support alone. Reassignment retains some useful structure through the query descriptor, historical exposure and broad similarity shape. It does not erase the chemical baseline.

At 1,629 calls the aligned model retrieves 1,586 reports, yielding 46 more [4.6, 118.1] than Komet. Reassignment retrieves 1,404 and chemistry/history alone 1,229. Adding the same fields to an already biological, pair-specific ranking model produces a much smaller AUROC gain of .0031 [−.00002, .00618]. The within-protein gain remains .0075 [.0007, .0143]. Average precision and classification performance do not consistently improve. The aligned-versus-reassigned treatment is stronger evidence for biological transfer than the smaller incremental changes to an existing predictor.

## Interpretation

Use the equal-workload analysis and the matched receptor-channel intervention as the main scientific findings. Retain D and G as operating choices for future testing under validation with genuinely held-out proteins. Avoid a blanket claim that the historical precision deficit is solved. The independent challenge remains closed. Effects condition on trained scores and previous development choices, without an adjustment for examining many alternatives.

The signed ledger covers nine experiments, 612 fitted learners, 596 operating-rule rows and 2,960 metric contrasts with Komet. The original four-panel figure shows the screening and calibration results. The distinct-ligand results are in the subsequent comparison and component tables. Each receiver is a separate binary pair. All claims concern reported and sampled interactions in this benchmark, with no inference of measured selectivity or a full-system ablation of human-proteome retrieval.
