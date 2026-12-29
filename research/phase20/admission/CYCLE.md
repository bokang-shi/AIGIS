# Separating ligand effects, protein effects and interactions

The [observed-sign regression](TENSOR_RESULTS.md) distinguished recorded active and weak measurements on held proteins. A receptor reassignment retained much of that advantage. The new test asks whether a molecular contrast remains informative after removing *both* additive effects and preserving the exact opportunity to measure each pair. These are retrospective statistical tests on the original 2,117 eligible human proteins, distinct from the dated screens and from any independent reserve.

## Cohorts

Use the [same exclusions](FAMILY_HOLDOUT.md) and the exact historical C/P sign intersection of the [coupled model](TENSOR.md). Hold out either the entire Pfam-connected family or separately the protein with its exact sequence aliases. Remove associated historical chemistry and papers before reading historical signs. The main estimate combines five 179-recipient folds in each regime separately. Report the exceptionally large sixth component separately. The full 2,117-address competition and the 179-address diagnostic remain different tasks. Each role uses its original prediction opportunity and historical ligand representation. Modern features are not a dated knowledge reconstruction.

Collapse historical chemical aliases to a single ligand identity and conflicting signs to no observation. The graph contains *only* measured historical ligand–receptor edges. A measured active is one, a measured weak zero. Missing addresses are absent from the graph and never eligible for reassignment.

## What changes under exact margin controls?

Orient every recorded active edge from ligand to receptor, every observed weak edge in the opposite direction. A directed cycle alternates the two signs. Reversing it keeps the count of active and measured weak observations on **each ligand and each protein** and preserves every reported address. An edge can vary under these constraints exactly when it lies on a directed cycle. For the converse, two assignments with equal margins differ by an edge set with equal in- and out-degree at every vertex, hence a union of directed cycles.

Define the primary interaction data by edges with endpoints in the same nontrivial strongly connected component. Report how many edges, ligands and receptors remain and how often paired crossovers on four vertices exist. Draw sign controls by repeated random walks extracting edge-disjoint cycles, reversing each chosen cycle with probability one half, then changing the walk order. Recheck every margin after every pass. This is an exact *constraint*, not a claim of uniform random sampling over all feasible assignments. Keep a separate comparison on all measured addresses with ligand and receptor effects explicitly removed. Quantify how much signal can ever be changed by this control.

## Why the test matters

The label of a singly observed molecule is fully determined once its active count is fixed. Projecting it out makes clear which conclusions rely on genuine comparisons across multiple measurements. A result can be useful in sign discrimination on a supplied pair while failing to retrieve any newly omitted receptors in full competition. Both tests are necessary.
