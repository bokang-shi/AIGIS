# Repeated double exclusions

These scripts restrict each fit to the training side of both cluster boundaries. The development records contain 14,928 BindingDB pairs and 9,766 BioSNAP pairs. Six allocations each give 16 disjoint assessment rectangles. No observation enters training merely because it is outside the one cell being assessed. Either the molecule-side or protein-side boundary is sufficient for exclusion. Repeats reuse the same pairs. The independent challenge is separate and closed.

## Designs

- [Nested density](DENSITY.md) learns from doubly held predictions inside a training rectangle. The paired controls replace protein information or exchange identities.
- `variance22.py` fits a restricted likelihood model with molecule, protein, interaction and incidental group components, including aligned, chemistry-only and reassigned controls. Estimate variance within each retained rectangle. Incidental effects have zero covariance with held entities.
- `condition22.py` projects seven molecule views and fourteen protein views into tokens. Two-way multihead attention and gated pooling predict a logit. Matched training adds contrasts within molecules and within proteins. Subtract cross-averages against 24 fixed training partners per side to separate pair terms from both marginal effects. The accounting identity is checked at each saved epoch. The pointwise model has the same network and no grouped loss. Reassignment exchanges whole receptor profiles within the fitted and omitted sides separately.

Every use of a prior score, choice of mixing strength or selection among epochs is development work. The two cohorts have different sampling mechanisms. A gain in classifying individual pairs can accompany a loss in ranking targets for a particular molecule. Inspect all four primary columns and the supporting paired estimates.

## Reproduce with archived inputs

Use Python 3.11, PyTorch with CUDA for the two GPU methods, NumPy, SciPy, threadpoolctl, scikit-learn and LightGBM. Work from this folder. Include the sibling repository folder `research/phase20/crossed` on `PYTHONPATH`. It supplies the same six hash-pinned support files. Use allocated compute, with `THREADS` bounded by that allocation. The study expects the environment below.

| Key | Meaning |
|---|---|
| `CZ` | Archived crossed development root, with the two hashed inputs under `inputs/` |
| `XIX`, `XVIII` | Previous campaign roots used by the registered readers |
| `XX` | Prior release containing the feature receipts, sealed comparator archives and prior forecasts under `crossed/` |
| `XX_SCR` | Regenerable representation cache with `crossed/axes_a/` |
| `XXII`, `SCR` | New persistent results root and a separate scratch root |
| `SLOT`, `PBS_JOBID`, `REL` | One-based partition number, scheduler provenance and immutable source version |

For one dataset, the following commands use a single worker. Each GPU training script is restartable. For the actual parallel allocation see [plan.json](plan.json), where `ops/team22.py` expands the listed slots, worker count and thread count. Only score a series after its partitions have completed. For a fresh run choose an empty output root.

```sh
export SLOT=1
python density22.py bindingdb densityA 1
python report22.py bindingdb densityA density densityA
python variance22.py bindingdb remA aligned,reassigned,chemistry 30 1 1 96 1.5
python report22.py bindingdb remA variance remA
python condition22.py bindingdb attnA aligned,reassigned,pointwise 0 96 1 0 15
python conditional_read22.py bindingdb attnA attnA aligned,reassigned,pointwise 1 15
```

Replace `bindingdb` with `biosnap` for the other cohort. Digest checks are part of the protocol. Receipts identify the specific code, input masks and output tensors. The attention fits store the exact training indices, view landmarks, projected-coordinate digests, initialisation seed, partner samples and parameters after epochs 3, 7 and 15. None of these archives are distributed here.
