# Conditional exchange of target rankings

A predictor can rank well by repeatedly returning proteins that are often
reported. To test how much the actual molecular match adds, keep each
query's target slots fixed and replace only the selected part of the
ranking with the equivalent part of another query's prediction. Match
the exact pattern of movable positions and an optional group such as
data source. Each other eligible query in that group has equal weight.
Singletons retain their rankings. The reference is a development
diagnostic. It does not estimate the true negative rate or provide a
significance test.

```python
from aigis.phase17.protein.conditional_exchange import conditional_exchange

out = conditional_exchange(
    rankings=[[9, 2, 7], [3, 1, 2], [3, 7, 1]],
    positive_query=[0, 0, 1, 2],
    positive_target=[9, 2, 2, 7],
    movable=[[False, True, True]] * 3,
    strata=["panel"] * 3,
)
print(out.map_at_k, out.expected_map_at_k, out.excess_map_at_k)
```

Inputs are completed rankings, one row per query. Query IDs in the paired
positive arrays are zero-based row indices. The target identifiers may be
any consistent non-negative integer codes. Pass all known positives that
belong to the evaluation universe, including any positives at fixed
positions. No protein can occupy both a fixed and an exchangeable position
within a group. Leave out the mask to exchange entire rankings. Omit
strata to match the masks alone. Queries without a known positive are
excluded. Pass a precomputed group code for more than one matching factor.

For each query, average precision is the sum of the precisions at relevant
ranks divided by the smaller of the number of positives and the list
length. MAP and recall give each eligible query one vote. The hit count
adds up all recovered positives. For a matched group of size m, the
expected sum over different partners equals the sum over every ordered
pair, less the observed diagonal, divided by m−1. The implementation
evaluates this exactly by counting individual and co-occurring positives.
Fixed hits are retained in the precision numerator. It avoids creating an
m by m matrix. Temporary storage scales with the number of ranking entries
and the sum of squared positive-list lengths, so use sparse target lists.

An excess near zero indicates that exchanging assignments among similar
queries has little net effect. Large positive excess means the specific
query assignments add information under that comparison. The effect can
include study design, chemical series or other associations linked to query
identity. Report the number of exchangeable queries and the matching
scheme alongside both absolute scores. This diagnostic needs no retraining.
