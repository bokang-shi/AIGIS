# AIGIS 1.3.0 · Release evidence

**Decision** Keep the existing full-proteome Additional targets ranking. The corrected ensemble changed most lists but improved no positive compound on the matched comparison. The revised evidence bank and eligibility checks ship independently of that decision.

## What was tested

The comparison used ChEMBL 36 development data and the full human proteome. It tested the signed response ordering component of a corrected 16-model ensemble on the incumbent's candidate lists. Four fits were assigned to each of four held-out partitions. Each compound used the four models routed to its partition. A separate experimental ordering stage was left out. The comparison did not change the ordinary Target prediction model.

- **Cohort.** Retain direct, same-parent binding observations first published in 2024–2025 with an unambiguous sign and matching representative. Exclude prior registrations, family-only assignments, conflicting dates, training overlaps and cross-database duplicates. The resulting set comprised 29 parent groups, 19 documents and 48 measured pairs.
- **Fit separation.** Check the outcome pair keys and document IDs against all four corrected training banks. Check that each query group is absent from the fitting rows of its assigned partition. Earlier measurements for that parent remain legitimate profile inputs. Freeze the request list and comparison rule before scoring. Keep the independent reserves closed.
- **Matched inputs.** Use the archived 2023 shortlists, known-pair masks and protected positions for both orders. Preserve list membership in the full shortlist. Count only the first ten positions, or fewer if a list is short. This is a retrospective comparison with models fitted through 2025. It cannot establish prospective performance.
- **Selection rule.** Require a positive lower paired confidence bound on the change in MAP@10, no loss of active recovery, no increase in measured weak hits and enough positives in both routes. No tuning on these cases.

## Paired results

| Metric | Existing | Corrected ensemble | Change |
|---|---:|---:|---:|
| MAP@10 on 9 groups with positives | 0.701058 | 0.699074 | −0.001984 |
| Hit@1 on positive groups | 6/9 | 6/9 | 0 |
| Active pairs recovered at 10 | 9/11 | 9/11 | 0 |
| Measured weak pairs returned at 10 | 11/37 | 11/37 | 0 |
| Suggestions across 29 groups | 281 | 281 | 0 |

Average precision sums precision at each observed active hit and divides by the smaller of ten and the number of eligible observed actives for the group. Groups without a positive contribute to weak-pair counts only. Unmeasured pairs remain unknown. AP tied on eight positive groups and fell on one. Twenty-six of the 29 issued lists changed. With 20,000 paired resamples of positive groups (seed 130), the descriptive 95% percentile interval for the change was −0.005952 to 0.000000. The four weak-history groups had no eligible positives. The small sample and shared publications limit precision.

**End-to-end check.** Running the same parent requests through each current deployment left 12 eligible measurements across ten groups after matching the live masks. Neither policy recovered the one active. The existing policy returned zero of eleven weak pairs and the refit returned one. Both supplied 90 suggestions. The live check is too sparse to establish a performance estimate. It is separate from the frozen-frontier comparison above.

## What changed in the evidence

The deployment supplement supplies 216 query-only parents and 316 identifier mappings. It leaves the fitted reference and benchmark inputs unchanged. Registration and sequence-equivalence checks exclude known interactions before additional suggestions are selected. Source review can withdraw a potency sign without reopening a measured target.

For LC3B the operator review withdrew 150 imported signs across 149 groups. The [original source, Example 23, Table 11](https://patents.google.com/patent/US11021457B2/en) reports micromolar intervals. Of those observations, 111 support a weaker range and 39 cross the 1 µM boundary. The overlay retains the exclusions without creating replacement labels. No change was made to the activity threshold.

## Software and output regression

Two example parent structures were replayed with each catalogue and four settings per catalogue. Independent Balanced, Independent Balanced with relative activity, Joint Balanced and Independent Selective produced identical result objects to the 1.2.2 interface candidate under matching admission conditions. This covers 16 query results and 160 target rows, including ranks and evidence. It tests software parity on those fixtures. The [historical benchmark tables](benchmark-comparison.md) retain their own configuration and denominators.

The fitted browser issued ten additional suggestions for each of five known medicines under both coverages. None of the 100 suggestions appeared in the corresponding recorded history. The guided example issued a list for the recipient only. Sildenafil resolved with 154 historical target entries, while an unknown identifier was withheld. These are functional checks and do not supply experimental validation of new interactions.

See the [architecture](../architecture.md), [installation instructions](../research-release.md) and [Additional targets guide](../additional-targets.md). The private outcome rows, model files and deployment histories are excluded from the distribution.
