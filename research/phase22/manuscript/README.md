# Manuscript evidence index

**AIGIS research release 1.0.0rc1 · Development evidence**
Use the study names below to find the matched comparisons. The main unit of inference is rarely an isolated interaction. Results on repeated allocations, reference subsets or libraries often share the same underlying molecules. The independent evaluation reserve is closed.

Start with the [complete original-roster comparison](../evidence/trajectory/README.md), including the main ablation and sensitivity variants.

## Primary questions

| Claim supported by the experiment | Matched evidence | Scope and counterevidence |
|---|---|---|
| Molecular neighbours can improve retrieval for a new annual library. | [Debut in 2023](../evidence/ranking_year/README.md). With fitting through 2022, MAP@10 increased from .589119 to .603265 on 25,379 positives. The paper-clustered interval for the difference was [.004993, .023299]. | Among 23,227 positives with new frameworks the change was +.014580 [.004676, .024484]. Library composition matters. The [24 additional layouts](../evidence/joint/repeated/README.md) document sensitivity on the separate later development bank. |
| A protein's functional identity conveys information beyond molecular history, assay support and family membership. | [Refitted omission](../evidence/biology/README.md) and [520 matched fits](../evidence/biology/blocks/README.md). Within-family and support reassignments lost .010944 and .017566 MAP@10 in Independent and Joint Prediction, respectively, for the functional mixture. | The matched molecular control preserves historical receptor-specific assay information. This is a test of added protein evidence. Functional assignment also returned more measured weak interactions at ten. |
| Competition improves when biological information reaches the nominated targets and the peer message. | [240 refits](../evidence/biology/competition/README.md). On 14,631 later positives the five-view Joint model gained .026396 MAP@10 over chemistry and .024203 over equal-capacity reassignment. Both contrasts hold the chemical contact learner fixed. | The direct control returned 465 fewer weak pairs at ten. In the two-view system with protein-informed contacts, increasing the cost of measured weak rivals recovered 36 more actives and removed 240 weak returns relative to the same equal-cost fit. |
| Receptor support changes the value of a held-protein classifier. | [Same training records as Komet](../evidence/f5_receptor/komet/matched/README.md). The 18-forecast specificity mean gained .05412 AUROC and .04114 AP. It recovered 1,830 of 2,578 reports in 1,942 calls. The matched Komet mean recovered 1,746 in 1,974. | Sampled non-reports do not establish inactivity. Compare [one-assignment costs](../evidence/f5_receptor/komet/matched/transfer/) and [threshold sensitivity](../evidence/f5_receptor/komet/matched/intervals/uncertainty.tsv). Re-estimating operating points widens uncertainty. The historical Komet and matched Komet rows answer distinct questions. |
| Ranking candidates already under consideration can improve a fixed benchmark. | [Admission study](../evidence/ranking_admission/RELEASE.md) and [polar-chemistry contrast](../evidence/ranking_polar/RELEASE.md). Historical count and survey variants reached .778496 Independent and .823596 Joint MAP@10. [Ordering ranks 2–10](../studies/ranking/study_v12/README.md) brought them to .779525 and .824526, with increased weak exposure at three. | This retrospective study uses the [historical assay extension](../evidence/ranking_history/RELEASE.md). The local polarity effect is concentrated in a galectin group. Reassignment within assay strata can recover it. Report the result before that contrast as well. |
| A historical response signal can reduce weak returns at fixed list depth. | [Installed mode comparison](../evidence/operating_modes/README.md). In the established Joint comparison, Agreement Selective reduced 7,014 weak returns to 6,734 and retained 14,735 of the Balanced count of 14,748 active returns. The leaders stayed fixed. | Counts describe measured returns across 18,323 inputs. This endpoint depends on ascertainment. The same trade-off needs a separate study on reviewed coverage. |

## Secondary questions

| Study | What belongs in a results table | Interpretation |
|---|---|---|
| [Nested two-way generalisation](../evidence/crossed/episodic/README.md) | In six BindingDB allocations the aligned correction increased within-drug concordance by .003799, with a gain in every split. After averaging scores the difference was −.000623. BioSNAP AUROC increased by .000791 in the mean. | The two aggregation procedures differ. Reassigning the auxiliary signs retained much of the BioSNAP effect. |
| [First report and exposure](../evidence/discovery/pulse/README.md) | Annual neighbourhoods retained 121 of 2,748 unfamiliar active pairs. The union of 18 lists put 154 within reach across 14 of 74 receptors. | A variable-size oracle union does not establish a single-list gain. Exposure alone recovered none at ten. |
| [Combined competition for new receptors](../evidence/discovery/ADMISSION.md) | The selected 2,000 switches gained 23 active pairs with no displaced active. Permuting proposed targets and fixing their identity give very different comparisons. | Just two receptor families supplied these gains. Put the restricted 121 of 2,748 discovery result on a separate line. The complete competition MAP interval includes zero. |
| [Two unfamiliar partners](../evidence/crossed/PERMUTATIONS.md) | BindingDB .714970 AUROC and .590308 AP under the distinct donor exclusion. BioSNAP .828342 within-drug ordering under the strict exclusion. | The two sources differ in label semantics. These methods have extra supervision. Include the [recipient-only controls](../evidence/crossed/README.md), the pooled estimator and both partner directions. |
| [Response and DTA Atlas](../evidence/response/README.md) | Split by endpoint, query axis and assay context. Mixed drug-wise AUROC and the within-paper Kd comparison lead to different conclusions. | Count a measured weak response only where the assay definition establishes it. Report raw Atlas heads separately from fitted or transformed comparisons. |
| [Opposite preferences](../evidence/h6/README.md) | The exploratory reversal ordering reached .846179. A [different specialist](../evidence/h6_source/README.md) got both choices right in .581015 under the same screen weighting. | Neither result reverses the single-choice deficit to PPB3 or PPB4. Six screens share many molecules. Include a sensitivity analysis of weighting. |
| [Kinase generalisation](../evidence/kinase/README.md) | Compare both the rank of the first correct kinase and active recovery across all ten slots. Include receptor exposure and coverage. | PPB3 remains particularly strong in this specialist setting. Keep the closed kinase evaluation separate. |
| [Approved drugs](../evidence/c2/RESULTS.md) | 53 first hits versus 51 for a matched PPB3 mean. Four AIGIS-only hits and two PPB3-only hits. | The difference involves six discordant drugs. Use paired uncertainty. Do not combine the broad target space with the human panel. |
| [Temporal retrieval](../evidence/h1_slate/README.md) | One exploratory list leads 55 of 55 available historical metric cells. [Dissent analysis](../evidence/h1_dissent/README.md) and [shared peer access](../evidence/h1_libraries/README.md) give the relevant controls. | The comparisons share outcomes. They are separate from the [23 historical deficits](../evidence/register/README.md). |
| [Software throughput](../../../docs/cpu-acceleration.md) | State the installation, model, CPU, thread count, batch, peak memory, warm-up and measured scope. Include the [target index](../../../docs/target-index.md) and [repeat handling](../../../docs/repeat-acceleration.md). | Repeated identities, cache effects and cold startup can dominate different workloads. [Historical H timing](../../../docs/historical-throughput.md) describes another executable. |

## Reproducible material

- [Protein evidence and peer transfer](figures/biology/CAPTION.md) connects the molecular omission and sender–recipient experiments.
- [Held-protein precision](figures/f5/CAPTION.md) and [equal workload](figures/f5_reciprocal/CAPTION.md) use the historical comparator. The equal-training follow-up has a separate [summary](../evidence/f5_receptor/komet/matched/public/summary.tsv).
- Each figure directory contains a drawing program, vector output and input checks. Use its caption to identify the estimand. A numeric row with a different comparator version cannot replace the indicated source.
- [register22.py](register22.py) reconstructs the 23-row historical comparison from earlier released tables. [response22.py](response22.py) checks the aggregate response comparisons. Both run without arguments for verification. They require no model weights.

Run these checks from the repository root with Python 3.11 or later and the packages used by the corresponding scripts.

```sh
python research/phase22/manuscript/trajectory22.py
python research/phase22/manuscript/register22.py
python research/phase22/manuscript/response22.py
python research/phase22/studies/biology/check.py
```

For an independent test, choose one prespecified policy, archive its configuration, input restrictions and thresholds, and define the statistical unit in advance. Keep any later choice based on those outcomes outside the primary comparison.
