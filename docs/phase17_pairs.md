# Joint prediction for new molecules and proteins

This research module ranks a proposed compound-protein pair when neither cluster has labelled examples in training. It needs similarities to training entities. It can score a single pair in isolation.

Use Python 3.11, NumPy, SciPy and PyTorch. The included example uses synthetic matrices and fits its own readout. Run it from an installed checkout with

```bash
python -m unittest discover -s tests -p 'test_phase17_pairs_workflow.py'
```

## Fit on one source

1. Collect binary observations with molecule and protein IDs and one cluster per entity. Use `mode="measured"` for active versus measured weak responses. Use `mode="catalogue"` for recorded interactions versus sampled unreported pairs. These labels answer different questions.
2. Pass the cluster IDs per observation to `crossfit.episodes`. For each of nine intersections, omit all observations sharing **either** held group. Calculate the following features using only that episode's reference. Keep a separate evaluation set.
3. Use `crossfit.chemical_kernel` and `crossfit.receptor_kernel` to combine molecular and protein similarities. The former fits scales on the reference rows and returns a fingerprint component. The latter combines positional and curvature similarities. Pass the two square reference kernels to `donor_roles.DonorRoles`, along with contiguous entity indices, binary outcomes and clusters. Its `predict` method uses cross-kernels in the same column order. This gives signed contributions, donor confidence and response gradients.
4. Use `crossfit.ligand_views` and `crossfit.protein_views` to combine similarity matrices into four views per axis. Index these tensors by query observation and distinct reference entity. Call `transfer.pair_moments` to calculate the label-specific means of ligand similarity, receptor similarity and their products. The model compares actual pairings with the expected products if the two entities had been reassigned independently within each class.
5. Restore observation order and call `paired_predictor.fit` with roles, moments, labels, IDs, cluster IDs, episode IDs and the selected mode. It combines a regularised logistic readout with two small neural networks. Both use point labels and matched comparisons within ligands and within receptors. Save the returned arrays with `numpy.savez`.
6. Rebuild the feature generators on the full training set. For a new pair use `paired_predictor.predict(state, roles, moments, components=True)`. The `primary` score includes signed transfer with a second regularisation strength and the neural interaction correction. The `control` score gives the static comparison. Use higher scores for earlier ranks. Fit any decision threshold on disjoint development examples.

The exact donor solver stores a dense observation Gram matrix. Budget at least four bytes per squared reference count, plus descriptors and working memory. The supplementary exposure model and alternative kernels are separate experiments.

## Tests and optional acceleration

Run all checks with `python -m unittest discover -s tests -p 'test_phase17_pairs*.py'`. The NumPy moment calculation works without a compiler. Linux users can build the optional native routine with

```bash
g++ -std=c++17 -O3 -fPIC -fopenmp -shared src/aigis/phase17/pairs/native/joint_moments.cpp -o joint_moments.so
export JOINT_MOMENTS_LIB="$PWD/joint_moments.so"
```

The environment variable enables the native parity test. Pass the library path explicitly as `native=` to `pair_moments` to use it in a fit.
