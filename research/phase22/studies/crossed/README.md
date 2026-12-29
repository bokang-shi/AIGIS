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

## Direct tests of chemical fragments and protein words

Use the development coordinate arrays only. The chemical source is the signed Phase XIX development SMILES list. The corresponding signed sequence roster supplies a unique sequence address per receptor. The dictionary builder never uses outcome labels. Its registry is vocabulary, with no location, frequency, weighting or fit parameters. A word observed only at an assessment receptor is ineligible for a fitted model.

- `morpheme22.py` stores unfolded counts for five ligand and four protein token types. The protein words use exact letters, reduced alphabets and spaced patterns. The chemistry includes chirality for the Morgan, atom-pair and torsional features.
- `dyad22.py` selects terms with at least four training clusters on the relevant axis. For up to 1,520 chemical features and 2,000 protein tokens, form the full contingency table of their joint presence. Screen observed intersections with at least five training records against three statistics derived inside the retained rectangle. These use ordinary label deviation, a regularised two-way residual and a within-axis contrast. Retain up to 6,600 interactions per fit. An intersection is a co-occurrence in assayed data. It does not imply physical contact between a fragment and a residue.
- Estimate the regularised main-effects and conjunction model under binary logistic likelihood, then again with additional exact-drug and exact-receptor preference losses. Fit a drug-only predictor and repeat the combined fits using a fixed random bijection of the label-free receptor sequences. All outcomes, screens, pair samples and weights come from the training intersection. The matched seeds do not make aligned and rotated feature supports identical. This is a whole-pipeline control.
- `dyad_read22.py` checks the training indices, label digests, lack of overlap, saved packet digests and per-component forecast sums. It constructs the 96 test cells for each method and separates the historical mean over cells from scores pooled over an allocation and averages over six forecasts. The two ways to pool give different estimates. BioSNAP compares reports with sampled pairs. Interpret BindingDB as discrimination between the measured classes.

Using the same scheduled worker environment and access conditions as the earlier studies, run the feature builder with RDKit 2024.03.4. Preserve its output hashes and verify them against the input pins in the reader. The release and timing fields of independently regenerated signed receipts can change. Verify content first, then update any corresponding receipt pins in a new development version.

```sh
python morpheme22.py wordsB bindingdb biosnap
for dataset in bindingdb biosnap
do
  seal=$(sha256sum "$XXII/results/crossed/wordsB/$dataset/signed.json" | cut -d' ' -f1)
  python dyad22.py "$dataset" wordsB "$seal" dxB short,long,paths,mixed 1 0 96
  python dyad_read22.py "$dataset" dxB dxReadB short,long,paths,mixed 1
done
```

## Alternative ranking objectives with cluster effects

`profile22.py` estimates six kernel designs under seven losses. Drug and receptor clusters are both excluded as in the earlier studies. Training-only cluster and entity intercepts absorb repeated measurements. Test entities share none of those intercepts. The fit can trade off binary response, within-molecule target ranking and within-protein ligand ranking. The same positive-definite curvature bound is shared across the objectives. Separate fits compare chemical features, a shared kernel without cluster effects, a shared kernel with cluster effects, protein reassignment, a stronger interaction and a function/structure emphasis.

The synthetic derivative agrees with automatic differentiation, and a complete reversal of held labels leaves the synthetic coefficients and predictions unchanged. Apply the same source and digest requirements as above. Run the two halves independently in GPU allocations. The CPU grader checks all 96 cells and their withheld axes before scoring. The pooled score-mean estimand is separate from the historical mean within rectangles.

```sh
arms=chemistry,plain,mixed,rotated,pairs,functional
for dataset in bindingdb biosnap
do
  python profile22.py "$dataset" logitA "$arms" 1 130 0 48
  python profile22.py "$dataset" logitA "$arms" 1 130 48 96
  python profile_read22.py "$dataset" logitA logitReadA 1
done
```

The scripts preserve the dual coefficients, the kernel-construction seed and the training and evaluation indices per cell. Inspect the residual summaries before interpreting small differences.

## Randomised forests of ligand and receptor landmarks

The [study](forest22.py) draws its dictionary within each doubly retained rectangle. Its two families use 180 trees trained on the full retained set or 256 trees with an 80% bootstrap. The seven treatments separate compound-only, aligned, reassigned, sequence, conditional, main-effect and unweighted models. The sequence variant includes language embeddings. Conditional outcomes use the training baseline of each compound or receptor. The full-forest control makes its split decisions using the binary assay outcome. It also reports conditional leaf means using the complete retained subset. No held observation sets a threshold or defines a landmark.

```sh
for dataset in bindingdb biosnap
do
  python forest22.py "$dataset" forestA 0 0 96
  python forest22.py "$dataset" forestA 1 0 96
  python forest_read22.py "$dataset" forestA forestReadA 0,1
done
```

This uses a Linux CPU allocation with a fork-based process pool. Include the Phase XX helper folder. The stamp on each fit covers the inputs, split, training outcomes and retained packet. Forests are regenerated from the seeding recipe. The study preserves all held forecasts and split receipts.

## Auxiliary transfer between development panels

[Study results](../../evidence/crossed/TRANSFER.md) use only the two original source training sets. Match the source and axis hashes in [auxiliary.json](auxiliary.json). The [recipe file](transfer.json) identifies shared code in [the earlier crossed implementation](../../../phase20/crossed/) and the exact arguments and source digests. Keep those modules on the Python path. Regenerate the signed indices with `external22.py` using the two development dataset directories, axis directory and a separate empty output directory. The directory layout beneath the dataset root is one folder per source with its existing `cluster/source_train.csv`. Use the authenticated indices and manifest under `inputs/crossed/externalA`. The molecular source uses RDKit. The historical sequence-word matrices from the earlier motif study remain necessary.

The auxiliary fit constructs separate report, signed, conditional and sign-permuted matrices, downweights large panels and learns 128 paired factors per matrix. The conditional source subtracts a smoothed logistic contribution for each observed molecule and protein. Two levels of neighbour weighting project new points into this space using five compound fingerprints, molecular graph embeddings, sequence representations and local amino-acid words. All centring references for this step come from the auxiliary source.

Within each receiving training intersection, 192 randomly drawn training observations define corresponding molecular and receptor landmarks. Four independent draws support nine feature choices. Ridge fits use ordinary and within-axis centred residuals, with four loss balances. `separate22.py` constructs the auxiliary views. `readthrough22.py` fits those conditional models and seals the predictions. `through_grade22.py` verifies every training and assessment index and produces paired summaries. Recipes X and Y denote strict and distinct filters respectively. Neither student nor auxiliary scores belong to the released predictor.

The historical auxiliary receipt used Windows CRLF line endings. Git stores [the public receipt](auxiliary.json) with LF. The signed hash covers the original bytes. For an authorised replay, use this check from the study directory after generating the two files. It requires the original indices and content before writing the separate authenticated copy. Set the two directories to different paths.

```python
from pathlib import Path
from hashlib import sha256
import json

generated = Path("regenerated")
destination = Path("inputs/crossed/externalA")
original = Path("auxiliary.json").read_text(encoding="utf-8").replace("\n", "\r\n").encode()
assert sha256(original).hexdigest() == "d76dd019bc110b83a76b2555a92609ad554bfcb5b10b31308d089829153ec780"
index = (generated / "indices.npz").read_bytes()
assert sha256(index).hexdigest() == json.loads(original)["fingerprint"]
assert json.loads((generated / "signed.json").read_bytes()) == json.loads(original)
destination.mkdir(parents=True, exist_ok=False)
(destination / "indices.npz").write_bytes(index)
(destination / "signed.json").write_bytes(original)
```
