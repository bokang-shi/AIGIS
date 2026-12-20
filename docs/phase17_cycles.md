# Predicting changes of target preference

A molecule may be broadly active, or a receptor may respond to many compounds. A useful selectivity model should also detect when the preferred receptor changes between two molecules. This module fits an interaction score while keeping the number of active measurements fixed for every training compound and receptor. Use it on a binary, measured activity table for one endpoint. An unmeasured interaction has no row.

## Example

The first compound is active at the first target, and the second compound has the opposite preference. The similarities below describe two new compounds and two new targets.

~~~python
import numpy as np
from aigis.phase17.cycles.model import CycleModel, Support
from aigis.phase17.cycles.randomise import matched

support = Support.prepare(
    ligand=[0, 0, 1, 1], protein=[0, 1, 0, 1], active=[1, 0, 0, 1]
)
model = CycleModel.fit(support, np.eye(2), np.eye(2), ridge=0.5)
drugs = np.array([[.8, .2], [.8, .2], [.2, .8], [.2, .8]])
targets = np.array([[.7, .3], [.3, .7], [.7, .3], [.3, .7]])
prediction = model.evaluate(drugs, targets)
print(prediction.unit > 0)  # [True, False, False, True]
controls = matched(support, draws=16, seed=104)
together = model.evaluate(drugs, targets, controls=controls)
assert np.allclose(together.unit[:, 0], prediction.unit)
~~~

The inputs to fitting are two symmetric positive semidefinite similarity matrices indexed by training molecule and protein IDs, respectively. Each row at prediction time represents a single proposed pair. Each matrix uses the same columns as its training matrix. No other query pairs or assay identifiers enter the score. NumPy and SciPy suffice.

## Computation

Orient active edges from molecule to target and weak edges in the opposite direction. A label can change under the two sets of fixed margins exactly when its edge belongs to a directed cycle. Support.prepare retains the edges inside strongly connected components. It merges identical observations and rejects conflicting labels. If no such cycle exists, the table cannot identify an interaction by this method.

The model makes a sparse matrix N with one column for each independent cycle on the retained graph. At each vertex, the signed weights in a column sum to zero. For pair kernel K and measured labels y, the ridge coefficients are

    w = N [Nᵀ (K + λI) N]⁻¹ Nᵀ y

K multiplies the two training similarities for each pair of rows. For fixed support, adding any compound-only or receptor-only term to y leaves the fit unchanged. The calculation centres each query similarity on the corresponding retained training entities. Their product gives a vector q over edges. The raw result is qᵀw. The unit score divides it by the norm of the linear map from y to that result, with a floor of 0.00001. It is a relative ranking score. Its scale does not describe a probability of activity. The main memory cost is quadratic in the retained edge count.

To study an actual reversal, score both molecules at both proteins with a single model trained outside both molecular and both receptor groups. Add the two active-minus-weak margins. A positive sum means the relative order changes in the expected direction. Both margins must be positive to call both preferences correctly. Keep this endpoint separate from general association recovery.

## Optional conditional controls

The sampler starts a random walk on the oriented graph and reverses its first directed cycle. The reverse trajectory has the same probability. The observed edges and both active count margins remain unchanged. The resulting Markov chain targets the uniform conditional assignment distribution. Its finite draws may remain correlated.

A Python sampler is included. The optional C++ sampler is faster for large graphs and uses a different random generator. Compile it locally with a C++17 compiler if desired.

~~~bash
c++ -std=c++17 -O3 -shared -fPIC src/aigis/phase17/cycles/native/alternating.cpp -o alternating.so
~~~

Pass the absolute local library path as the library argument to matched. For the optional native tests, set CYCLE_LIBRARY to this path. The tests also check the sampler against all valid assignments of a small synthetic graph.
