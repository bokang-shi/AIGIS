# Can a held-rectangle score distinguish two legal allocations of the same outcomes?

The earlier controlled refit changed signs in each training reference. Here the scores are already issued. The test addresses a different question. Can the forecasts prefer the observed labels to a legal counterfactual when every ligand and every protein has exactly the same number of positives? The test uses development outcomes only as comparison labels. The alternative assignment never enters a model, threshold or route.

## Unit of comparison

Use each of the 96 original held rectangles per dataset. Each row has one method-specific raw score in that rectangle. The same trained predictor scored all edges within that rectangle. The six assignments are related partitions of one panel. They do not supply six independent datasets.

Let `Y` be the vector of observed outcomes and `V` an admissible assignment on exactly the same occupied drug–protein pairs. Both have the same positive degree at every ligand and receptor. Each duplicate raw pair is frozen. The contrast is the dot product of `Y − V` and the score, divided by the number of observed positives moved. Standardise each method within the held rectangle using its own mean and population standard deviation, floored at 10⁻¹⁰. A positive value means that the observed placement receives higher scores. Any additive ligand score plus protein score cancels from the numerator. The program verifies this with synthetic offsets and with separately fitted drug-only and receptor-only predictors. The numerical tie tolerance is 10⁻¹⁰ standardised units.

## What constitutes a cycle?

Direct each positive edge from ligand to receptor and reverse each negative edge. A simple directed cycle is an alternating set of edges. Reversing their labels is valid because each participating vertex exchanges one positive and one negative. Four edges are sufficient when two ligands have opposite outcomes at the same two receptors. Six or more edges can also support a legal change. Eligibility comes from strongly connected components after removing duplicated physical pairs.

Count simple cycles with the smallest ligand vertex as the unique starting point. Count each sequence once per rectangle. Deduplicate exact edge sets across the six assignments and average repeated margins for that edge set. Enumerating cycles can be combinatorially expensive. The diagnostic stops at 20,000 cycles or 200,000 traversal states per rectangle. If a rectangle reaches either bound, exclude it from the complete-cycle summaries and label its counts incomplete. Eligibility and the optimisation-based contrasts remain valid in these rectangles. The reported number of cycles is exact only when no bounds were met.

Separately, use three independent continuous-cost alternatives and one maximum feasible sign change in each rectangle, under the constraints of [the training intervention](CYCLE.md). These contrasts weight rectangles by the number of moved positive records. A method's concordance counts positive margins plus half of tied margins. A zero-movement rectangle contributes coverage only. A maximum change can be much smaller than the number of edges individually eligible for change.

## Scope

The analysis is exploratory and follows inspection of the aggregate graph results. Filters use only cycle eligibility. They may select a narrow, heavily measured set of interactions. Overlapping cycles share outcomes and the models share training examples. Concordance and counts therefore describe these records. A binomial confidence interval over cycles would be misleading. The primary full-panel effect tables retain their original cluster-based uncertainty.
