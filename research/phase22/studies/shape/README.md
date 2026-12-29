# Molecular geometry and measured receptor preferences

This is an active development experiment. It addresses a persistent loss against the PPB methods on two screens. The registered six-screen metrics, weighting alternatives and assignment boundaries are in [H6](../../evidence/h6/README.md). There is no route to select the experimental models from the installed predictor.

## Hypothesis

Can approximate spatial organisation of typed atom pairs tell us more than their chemical graph distance for compounds with no close historical match? The nearest radius-two match to any of the 1,329 screen IDs has similarity below 0.50. The prediction stage never sees a study identifier, a measured panel mask, a comparator score or the active count of a query.

- Choose the largest fragment by heavy atoms. Check the stored radius-two fingerprints before extracting the fragment on the historical and six-screen axes. Obtain up to two deterministic ETKDGv3 draws with explicit hydrogen atoms and retry from random coordinates on embedding failure. These approximate free-ligand geometries cannot identify the bound pose.
- Compare linearly interpolated distance profiles of the 28 unordered atom-type combinations in 12 bins. Compare one conformation with the matching coordinate permutation. Compare two draws with topology on identical eligibility, 60 USRCAT moments, a combined representation, and a ridge residual after projecting out the graph. Count missing conformers separately.
- Restrict the historical analogues to the B/C/P23 population. Fit every centring parameter using historical molecules. Standardise similarities independently for each receiving molecule against its eligible history. Use both concentration scales and aggregate each historical target and endpoint independently. Measured activity and weakness are distinct. One view centres potency on the other measured targets of the same molecule and endpoint.
- Score all 396 supplied receptor candidates for all 1,329 structures across the three historical lanes. Only then gather the requested endpoint and receptor pairs. Retain 27,338 distinct requests for subsequent processing. The positive-only historical lane contributes no measured weak labels.
- Compare matched objective refits with direct, transferred, reassigned and pocket-based receptor information. Training includes the other screens subject to chemical-group exclusions. The loss is a weighted combination of logistic choice and opposite-preference order on an antisymmetric margin. Every outer fold fits three seeds for each of three objectives. Half-length and final checkpoints contribute 35% and 65% to a vote, respectively. The same recipes are used for all six screens. The preselected comparator for each feature design is its mixed vote averaged equally with the historical ordinary margin. Any retrospective search leaders require a separate label.

## Execution with private inputs

Only run on scheduled workers with the original access-controlled input manifests. Use the study directory as `SRC`. The paths `WORK`, `XVIII`, `XIX`, `XXII` point to the historical input snapshots and the current study root. Set `SCR` and `TMPDIR` to regenerable worker storage, `THREADS` to allocated cores, and `REL`, `UNIT`, `SLOT`, `PBS_JOBID` to the release, stage, shard and scheduler identifiers. Use POSIX with NumPy, SciPy, threadpoolctl, RDKit 2024.03.4 for geometry, LightGBM 4.6 for learning and a C++17 compiler with OpenMP. The trainer is CPU-only. Set `CUDA_VISIBLE_DEVICES=-1` and one BLAS thread per outer worker. The similarity jobs can use threaded BLAS.

1. From six independent workers with one-based slots and 24 CPU cores each, run `python shape/spatial22.py geoA dual 6 4096`. It checks the approved original structure packet, the historical structure assembly, ligand and fingerprint boundaries, and the population manifests. Shards are resumable by digest.
2. After all six succeed run `python shape/gather22.py geoA`. The collector checks every row, shape count and digest, and compares per-type mass before and after the transformation. Preserve `XXII/results/geometry/geoA`. Its dense matrix under `SCR` can be rebuilt.
3. Run `python shape/channels22.py geoA molecularA matched,single,permute,shape` and `python shape/channels22.py geoA molecularA moments,residual,joint`. A small diagnostic using the historical indices and synthetic similarities is available with `python shape/channels22.py geoA smokeB none test`.
4. After both evidence bundles succeed run `python choice/spatial_run22.py molecularA shapeChoiceA shapeReviewA` with 24 CPU cores. A six-worker dispatcher verifies or fits the full grid. Training certificates and compact predictions reside under `XXII/results/choice/shapeChoiceA`. The independent reader checks every role and signed prediction before writing `XXII/results/choice/shapeReviewA`. Keep the models under `XXII/models/choice/shapeChoiceA`.

The structure bank covers 746,361 ordered records across all approved studies. Duplicate molecules on separate research axes count as separate records. Historical membership is defined by the explicit row ranges in `gather22.py`. Including other structure axes in the same store confers no right to use their outcomes. The selectivity study uses only the historical and six-screen axes. No independent test set, clinical claims or production update are involved.

## Orientation and triangle study

[Design](TRIANGLES.md) · [Execution record](triangles.json) · [Preference study](../../evidence/h6_geometry/triangles/README.md) · [Six kinase studies](../../evidence/kinase/triangles/README.md)

Run the point extraction, site generation and vote stages in order with the original historical axis and the fixed B/C/P23 and kinase inputs. Run the two graders separately. The choice, kinase and native helpers are siblings under studies. Their historical inputs and the model archives require authorised access. The comparison tables are public.
