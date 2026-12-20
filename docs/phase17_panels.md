# Correcting a cold prediction for reference panel coverage

A drug and its possible protein target can both be absent from a training catalogue. Two useful questions then are how many similar pairs were measured, and whether they were measured more often than the individual counts of similar drugs and proteins would suggest.

## Compute the evidence

For each pair in the measured reference, let d and t count its ligand's targets and its target's ligands. Each pair can participate in (d − 1)(t − 1) rectangles with a second compound and target. The opportunity rule weights a reference record by (dt)⁻⁰·⁴² divided by the square root of 1 + (d − 1)(t − 1), then normalises to mean one. This reduces the influence of densely sampled panels. Only the reversal control consults response labels when constructing these weights.

Supply query-by-view-by-reference similarities. The reference columns must contain only distinct entities in measured pairs. In each view, use larger values for closer neighbours. Drug rank cutoffs are 1, 4, 16, 64 and 256. Protein cutoffs are 1, 3, 9, 27 and 81. Add an all-reference cutoff. If a tie crosses a cutoff, defer the group to a wider neighbourhood. The result contains weighted counts of actives and comparators for each combination of query, views and cutoffs.

```python
import numpy as np
from aigis.phase17.panels import rank_cells

# Three reference drugs, two reference proteins, one new pair, one view per axis.
d = np.array([[[.72, .61, .18]]])
t = np.array([[[.61, .42]]])
pairs = np.array([[0, 0], [0, 1], [1, 1], [2, 1]])
y = np.array([1, 0, 1, 0])
cells = rank_cells(d, t, [[0, 0]], pairs, y)
assert cells.shape == (1, 1, 1, 6, 6, 2)
np.testing.assert_allclose(cells[0, 0, 0, -1, -1].sum(), 4.)
```

## Train and apply

1. Form inner episodes from the training source. Hold a set of drug clusters and a set of protein clusters out together. For each episode, construct counts for the held intersections after removing all records touching **either** held set. Reassemble these counts in the order of the original training pairs.
2. Fit the paired model's linear readout on the inner features. Pass its training offset and the cross-fitted counts to `state = fit(cells, baseline, labels, ligand, protein, episode)`. Use integer episode IDs. The readout uses the same point labels and within-entity comparisons as the paired model. Set `exposure_only=True` to omit the response-marginal channel when comparators are unrecorded associations.
3. On the full reference, construct fresh counts for new pairs. Add `predict(state, new_cells)` to the paired model's ranking score. Save the readout with `np.savez(path, **state)`. The correction changes ranking and does not produce a calibrated probability.
4. For the optional reference-size comparison, score the same queries against each reduced reference used in step 1. Let support be the arithmetic mean of the highest similarity in each drug and protein view. Pass full shifts of shape (n,), reduced shifts and support of shape (n,k) to `reference_contrast`. This extrapolates away from a soft average of the least similar reference subsets. Keep this comparison separate from the ordinary full-reference correction.

The evidence channels are log count, log observed-to-expected count and, optionally, the log ratio of expected positive to expected comparator counts. Each expected count equals the product of its row and column totals divided by its overall total. Training stores the location and scale of each channel. The readout uses pooled effects and shrinkage of view-specific deviations.

The implementation uses NumPy and SciPy with `aigis.phase17.pairs.cold_readout`. Run the synthetic checks with `python -m unittest discover -s tests -p "test_phase17_panels*.py"`.
