# One ten-target order across 55 historical comparisons

**Exploratory H1 study.** A fixed rule using earlier weak-response frequencies gave a numerical advantage over every available historical comparator on all 55 measured cells. Each molecule received one order of ten proteins. The same order was used for every endpoint. This is a development result against differently trained methods. Binding aggregates include IC50, Ki and Kd, so the 55 cells substantially overlap. A count of 55 wins cannot be read as 55 independent discoveries.

The strongest evidence concerns active recovery and mixed-panel ordering. Weak Kd exclusion was ahead by just one return and reverses after removing two influential sources. The intervention also recovers more measured actives than the earlier stringent policy at a cost in weak returns. The temporal audit below materially qualifies the original cohort.

## How to read the record

* [Original 55 comparisons](registered.tsv) retain all 107,869 original queries and the original training bank. Use `report_slack` and `paper_bound`. The underlying measurements include historical source overlap.
* [Screened 55 comparisons](screened.tsv) use one common restriction for every system, leaving 107,754 queries. Use `pruned_report_slack` and `pruned_paper_bound`. The prefix denotes removal of entire reporting molecules from the newly built earlier-history feature. The pre-existing response weights and nomination systems remain fixed.
* [Paired differences](paired.tsv) include nominal intervals and the minimum effect after removing one source or scaffold. [AIGIS contrasts](internal.tsv) compare the choices to the strongest prior single order by competitor tally and to the prior conservative order. The original and screened samples are two views of the same development data.
* [All tallies](tally.tsv), [retrieval checks](retrieval.tsv), [deletion counts](delete_one.tsv), [influential Kd pairs](kd_source_pairs.tsv), [source overlap](overlap.tsv), [selection history](search.tsv) and [replay instructions](../../studies/h1_slate/README.md) provide the supporting detail.

## Screened comparison

Each cell below gives the AIGIS primary and the strongest measured external score for that cell. The external column can therefore represent a different method for each metric. Full per-method results are in the [screened table](screened.tsv). A lower count is better for weak returns. The decimal preference is an average over mixed panels.

| Endpoint | Active returns | Weak returns | Preference | Mixed panels |
|---|---:|---:|---:|---:|
| Binding | 38,846 vs 31,947 of 47,187 | 1,804 vs 1,923 of 5,390 | .89815 vs .78567 | 1,895 |
| IC50 | 31,347 vs 26,013 of 38,365 | 1,671 vs 1,682 of 4,768 | .90510 vs .79794 | 1,716 |
| Ki | 6,893 vs 5,610 of 7,682 | 99 vs 189 of 442 | .82889 vs .76722 | 150 |
| Kd | 606 vs 495 of 1,140 | 34 vs 35 of 180 | .84503 vs .5260 | 29 |
| EC50 | 14,073 vs 11,761 of 16,720 | 439 vs 863 of 1,739 | .96533 vs .87673 | 923 |

The active and weak denominators count distinct molecule, document, assay type, endpoint and target records after the applicable conflict filter. In each mixed panel a recovered active above a weak target earns one, below it earns zero and two unreturned targets tie at one half. The panel score averages all active–weak pairs. The endpoint preference averages panels equally. EC50 uses the earlier expanded binding and functional record pool with its separate conflict filter. Measurements between 1,000 and 10,000 nM are outside these two extremes. Censor directions must support the relevant inequality.

Each of the five endpoint groups contributes three measures against PPB3 mean, PPB3 max and PPB4 active max. The released ConPLex adapter contributes active recovery and preference. It lacks complete coverage for the weak-return comparison and that missing comparison is excluded. There are 45 PPB comparisons and 10 ConPLex comparisons. Match class R indicates common evaluation with different training resources. Every direct external value and denominator on the original cohort was reproduced against the [historical record](../../../phase20/competition/evidence/archived_direct.tsv).

## What changed

Let S denote `prior_XIX_stringent_selective` and C denote `hybrid_certain_selective`. Both are previous H1 biological interventions. Their names refer to the H1 historical experiment, separate from the installed modern ranking modes. Among the earlier single lists S achieved 54 wins and one loss. C had the strongest prior Kd profile but returned too many weak IC50 reports. The first historical log-odds comparison reached 54 wins, one tie and no losses. The subsequent primary `report_slack` and five sensitivity policies won all 55 numerically on the registered sample and again with the restricted prior and restricted recipients.

The rule takes S unless there is a genuine dispute with a mapped shared anchor. It requires molecular opinions for all disputed candidates and strictly more than half of the 36 earlier model opinions supporting every C-only target. The anchor is the highest S entry also in C. For every candidate, estimate the probability of a weak report given that this anchor is active. Earlier panels are keyed by molecule, publication, assay type and endpoint. Remove conflicting extremes by molecule and target. Shrink the target rate towards the overall weak proportion with prior weight 24, then shrink the anchor-specific rate towards that target rate with the same weight.

Use the entire C order if every C-only rate is below one half and the expected excess weak count of the C-only set over the S-only set is smaller than one combined working standard deviation. The [protocol](../../studies/h1_slate/RELIABILITY.md) gives the formula. This is a decision allowance for uncertain evidence, without an inferential interpretation. The `paper_bound` sensitivity instead gives each training publication one unit per reported target or directed pair, then checks that every C-only rate plus its working standard deviation is below one half.

On the screened Binding sample the primary gained 815 active reports over S, with an absolute difference of +.01727 and nominal 95% interval [+.00922, +.02533]. It also returned 175 more weak reports, a disadvantage of .03247 [.01041, .05452]. Preference improved by .00462 [.00091, .00832]. Across 80,453 screened positive queries, the primary recovered 80,743 of 109,189 mapped positives, versus 79,315 for S. Its MAP@10 was .661470 versus .660626, a small difference with an interval spanning zero. C retained .667628 MAP but returned 2,200 weak Binding reports. These policies occupy different operating points.

The paper-weighted sensitivity recovered 38,791 Binding actives, returning 1,759 weak. It returned 1,621 weak IC50 reports while retaining 612 Kd actives and 34 weak Kd. This is a useful alternative when weak returns matter more. It was examined in the same search.

## Where the evidence is fragile

For the primary, screened Binding recovery exceeded PPB4 active max by .14621 [.09804, .19437]. Binding preference exceeded PPB3 mean by .11248 [.05827, .16669]. Against PPB3 max, Kd preference was .84503 versus .34179 and Kd weak returns were 34 versus 35. The latter advantage was .00556 [−.20782, +.21893]. It reflects 22 favourable and 21 unfavourable discordances. The two largest mixed Kd papers supply 21 of 29 mixed panels. Removing both papers across Kd measures left 33 versus 19 weak returns among 134 observations. The Kd active and preference differences against PPB3 max remained favourable for all 36 omissions of two mixed-panel papers. The weak contrast had 13 wins, 7 ties and 16 losses.

The primary retained all 55 directions after 1,995 of 2,018 single-paper deletions and 19,655 of 19,671 scaffold deletions. The paper-balanced sensitivity retained all 55 after 2,011 and 19,663 such omissions. Each deletion removes every contribution from that group across all 55 cells while keeping forecasts fixed. The worst deletion left 53 wins for each policy. Group counts include groups with no discordant forecasts, so these proportions should not be read as probabilities of replication.

Paired intervals use the larger of the document- and scaffold-clustered standard errors with multiplier 1.96. The retrieval monitor clusters by scaffold. Forty-three of the 55 screened primary differences and 44 of the paper-weighted sensitivity differences had nominal positive lower bounds. These intervals do not correct for selection, multiplicity or sparse source counts. The [search ledger](search.tsv) discloses five successive rounds with 103 distinct full order arrays including controls, following earlier developmental research. The primary designation is local to the reliability round. Every list was frozen before its own grading, and prior results influenced subsequent questions.

## Source overlap and recipient restriction

The archived temporal screen found zero fitted-parent matches among the 323,810 response-training molecules. A wider ChEMBL 34 identifier audit changed the interpretation. Across the 80,777 eligible ChEMBL 36 extreme observations before endpoint-specific filtering, 36 activity identifiers were already present in the earlier release and response training. Document, assay, mapped target, endpoint and amount also agree on all 36. The original Binding sample contains 32 shared active and four shared weak observations on 12 queries. Five shared documents cover 13 queries and 37 Binding observations. The only shared Kd observation is active. There were no shared EC50 observations under this check.

The audit used registered aliases, archived connectivity, parent and active moiety relationships, the older reporters of matching activities, and all earlier document and assay IDs. It removes the full earlier reporter and related identities from the new history prior. This excluded 352 raw observations from 116 reporting molecules, leaving 323,694 earlier molecules. Its screened report model used 439,418 deduplicated extremes. Independently, the receiving screen removes all 13 queries associated with the earlier documents, the six inherited reference guards and 96 additional exact-fingerprint alerts. All comparison methods retain exactly the same query coordinates after restriction.

The audit directly investigates the accessible ChEMBL 34 archive and the designated public release-36 extract. ChEMBL 35 novelty is inherited from the archived query filter. No independent activity-level audit of release 35 or inaccessible competitor training sets is claimed. Earlier fixed components were not retrained. The new screen addresses detected source overlaps on these development records and cannot establish a prospectively unseen calendar cohort.
