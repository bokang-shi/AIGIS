# When a target can be named but would never be nominated

The same sign model judged measured active versus weak interactions more accurately when asked about every receptor. Using that score alone to retrieve ten receptors **reduced** recovery. The two results answer different questions. Evidence of a likely response matters after a target has been considered. Estimating which targets are likely to be assayed or active is a separate ranking problem.

## Same estimator, different candidate restrictions

A measured active–weak pair earns one if the active receptor ranks first, half for a tie, and zero otherwise. The primary preference score gives each molecule with both kinds of measurement one vote, averaged across all its opposing pairs. A nominated receptor beats an omitted one. If both are omitted, they tie.

| Development population | Mixed molecules | Pairs | Independent 16 | Joint 16 | Separate 32 | All 2,117 |
|---|---:|---:|---:|---:|---:|---:|
| First reports in 2023 | 2,664 | 4,777 | .812352 | .817390 | .820653 | **.885646** |
| Later eligible requests | 6,119 | 10,753 | .750233 | .759551 | .764133 | **.830265** |

The 16-receptor menus come from the earlier annual nomination models. The 32-receptor alternative scores every receptor against its own earlier donors before nomination. These are candidate counts. The final retrieval budget is ten.

All assays of the 2023 set were projected across 32,666 queries and 2,117 receptors without using the measured addresses to construct the order. After sealing the matrices, the previously requested 42,358 scores matched exactly. The later matrix contained 18,323 eligible queries. All 31,224 requested scores matched there too.

* In 2023 the difference from the Independent gate was +.073294. Paired 95% t intervals were [.043134, .103454] over 1,287 structure units and [.006786, .139802] over 133 documents. Of 2,664 queries, 507 improved and 159 declined. Only 2,640 of the 4,777 opposing pairs had both targets nominated.
* On later requests the gain was +.080032 with chemistry-group interval [.008549, .151515]. The four-library interval [−.035282, .195346] includes zero.
* At ten, 2023 MAP fell from .428047 to .329731 and censored preference from .805311 to .721326. Later MAP fell from .447410 to .325764 and censored preference from .736442 to .669076. These are sign-only retrieval diagnostics. They do not replace the complete predictor.

## Contribution of historical evidence

On the full 2023 mixed population, the previous Independent pair-plus-conditional model scored .778440. The historical sign forecaster reached .885646. The paired difference was +.107207 with structure interval [.055741, .158673] and document interval [−.00327, .21769]. It reached .773184 against .470785 on the 793 queries without a jointly nominated opposing pair. On the 2,405 previously unseen frameworks, the change was .772606 to .888859.

The broad single-receptor model compares a query to earlier active and weak ligands using five chemical views. It also uses coverage, assay and historical response summaries. The chemistry and full broad arms coincide because receptor-to-receptor correspondence enters only the paired model. This result supports receptor-specific chemistry and pharmacological history. It cannot establish a separate protein-biology effect.

The result is smaller against stronger later models. On 6,119 later mixed queries, the previous combined Independent model reached .864768. The exploratory Joint combination reached .876292, a paired gain of .011523 with a chemistry-cluster interval spanning zero. See the `series` comparisons in `comparison.tsv`.

## Calendar and identity sensitivity

Both panels are open development data. For 2023, the training examples are 2012–2022 first reports, with each feature set built from still earlier assay years. The 2023 method uses only records dated through 2022 for its final historical search. No earlier donor identity or document coincides with a receiving identity or document within the curated register. The later cohort uses historical training through 2023. Its year code denotes the subsequent development evaluation period. The earlier benchmark cohort and the protected request are absent from the later tables.

The original fixed register excludes conflicting signs across all historical years before applying cutoffs. Rebuilding each earlier year using only then-available signs and exemplars found 22 additional earlier contacts and ten ambiguous debut dates in the 2023 query set. The new refit holds the eligible identities and receptor catalogue fixed. Consequently this remains a retrospective exercise.

| 2023 as-of refit | Active–weak preference |
|---|---:|
| Earlier target-level prior only | .749829 |
| First 25 contact features of each sign | .812066 |
| Expanded assay and ligand evidence | **.894924** |
| Expanded evidence with known receiving frameworks excluded from both training and donor search | .853703 |

The expanded refit improved by .082858 versus the contacts-only refit. Paired intervals were [.062574, .103142] by structure and [.022713, .143003] by document. Restricting to 2,663 mixed molecules with unambiguous debut years gives .894885 for the expanded fit and .853648 after framework exclusion. The older `restricted` and `exclude` controls exclude frameworks only from fitted examples. Do not confuse them with the stronger `framework_broad` sensitivity.

## Reading and verifying the record

* `preference.tsv` and `gate_delta.tsv` cover common query sets, unrestricted signs, proposal gates, and sensitivity refits. `aligned` identifies unambiguous debuts. Paired t intervals and 8,192 cluster bootstrap draws are descriptive after development selection.
* `nomination.tsv` separates pairs with both, one or neither target offered. `retrieval.tsv` reports ten-target orders and their actual censored preferences.
* `policy.tsv`, `comparison.tsv` and `forecast.tsv` cover address-based diagnostics. The `both` scope includes every opposing pair for molecules that have at least one jointly nominated opposing pair. This differs from restricting the denominator to jointly nominated pairs alone. Antisymmetric pair models may produce nontransitive preferences.
* Run `python verify.py` to check published sources, signatures and aggregate arithmetic. Replaying forecasts requires the private inputs and historical fitted models. The independent reserved evaluations stayed closed and production was unchanged.
