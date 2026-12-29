# What changes when receptors select their chemical neighbours?

Forty-eight fitted attention networks represent 12 conditions and four exclusion roles, with one shared seed and 20 passes each. The network decides how to use a fixed set of historical chemical neighbours at each receptor. In each role, score all 2,117 supported receptors for every eligible molecule. Fixed chemical contacts then share predictions inside an unlabelled library. The four role libraries make up the main development comparison. The 408 policies were also evaluated in four alternative library layouts. The 2,040 policy estimates share the same queries and fits.

## Matched comparison

Use the same competition objective and chemical contacts in each row below. There are 18,323 queries, including 14,631 with a supported active and 6,119 with opposing measured labels. MAP uses only the former. The counts use all queries. The preference score uses only the latter. This is a later-query diagnostic with a different denominator from the historical fixed original series.

| Molecular evidence | MAP@10 | Measured preference | Active at ten | Weak at ten |
|---|---:|---:|---:|---:|
| Direct chemistry | .606112 | .736905 | 12,881 | 5,131 |
| Reassigned biology | .605241 | .709251 | 12,739 | 4,742 |
| Aligned biological views | .624400 | .756371 | 13,237 | 5,401 |
| Function only in addition to chemistry | .629551 | .755922 | 13,410 | 5,731 |

Against the reassigned network, aligning biology improved preference by +.047120 [+.002043, +.092196] and recall by +.026415 [+.001582, +.051247]. The 498 additional active returns accompanied 659 more measured weak returns. MAP improved by +.019159 [−.005451, +.043770]. Independent Prediction improved by +.018175 [−.001983, +.038334] under the same alignment contrast. Intervals are nominal 95% paired chemical-group intervals.

Among 2,278 molecules with several actives, the main Joint alignment contrast was +.05554 MAP [+.01717, +.09391]. In 590 distant mixed molecules, preference improved by +.05922 [+.00952, +.10893]. These are exploratory subgroup leads. Shared libraries, a single training seed and multiple comparisons limit generalisation.

## Decision

The top aligned attention policy reached .657827 MAP, below the stored .698367 comparator on this diagnostic. The attention model provides useful attribution evidence but cannot replace the incumbent. Retain the matched response and subgroup contrasts and the smaller functional specialist for a follow-up. Do not interpret the preference improvement as automatic weak exclusion.

[Design](../../../studies/biology/WITNESS.md) · [Run configuration](../../../studies/biology/witness.json) · [All policies](summary.tsv) · [Paired differences](contrasts.tsv) · [Subgroups](subgroups.tsv) · [Roles](roles.tsv) · [Libraries](allocation.tsv) · [Receipts](receipt.json)
