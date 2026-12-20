# Specific witness

This stage accepts the complete pre-pair candidate rows from Broad–General. It uses a labelled ligand history to adjust admission to the ten-target list, refine order and resolve pairwise disagreements. The full fit and the historical four-fold replay are separate models. The replay checks the implementation against private development artifacts. The full fit has no independent performance estimate.

## Inference

Use the AIGIS environment with NumPy 1.26.4, SciPy, LightGBM 4.6.0 and PyTorch 2.9.1. The predictor accepts an explicit private data root. It needs no compiler, training labels from the query or environment variables. For each fresh molecule use the full reference route `cohort="23"`. Only the historical ChEMBL 34 development route uses `"public_dev"`, which has its own donor pool and bypasses the historical dose step.

```python
from aigis.phase15.witness import Witness, inventory

paths = list(inventory(root))
model = Witness(root, device="cpu")
result = model.predict_details(features, cohort="23")
ranked_protein_ids = result.targets
```

`features` comes from the pre-pair stack. Use zero-based global coordinates on the 2,637-protein axis, restricted to the 2,117 shared targets. For n molecules and m candidate rows, supply these NumPy arrays.

| Fields | Shape and type | Meaning |
|---|---|---|
| q, t, source | m. int32, int16, int16 | Sorted local molecule index, target ID, nomination head. Keep the original row order with ≥32 unique candidates per molecule. |
| leader, front, prior, initial | m. float32 | Membership and order logits from the leader and portfolio, respectively. |
| first, sort, measured, record, bio, guard, chem, drug | m. float32 | First-stage scores, activity and observation estimates, biological offsets, joint selection and response. |
| broad, general | n × 10 or wider. integer | Original first ten predictions per expert on the shared axis. |
| fp | n × 5 × 256. uint8 | Packed bits in the molecular encoder's original view order. |
| article, distB, distC, distP23, distW | n. float32 | Predicted article probability and four historical reference similarities. |
| group | n. int32, optional | Known donor group in the supplied history's namespace. Omit when unavailable. |

The returned `targets` are in final prediction order. `scores` carries each protein's pre-dose ranking logit, so sorting these scores again can undo a pairwise correction. `before_dose` and `pre_dose_scores` retain the original order. `nominees`, `entry`, `front` and `acceptance` expose the 46 slots before selection. Ignore slots with ID −1.

The standalone NumPy 1.26.4 route uses the original sort behaviour. If the host uses NumPy 2.4, pass `supply=worker_top14` to `Witness`. The callable sends the masked float32 mass matrix to a NumPy 1.26.4 worker and returns `aigis.phase15.witness.top14(mass)`, an integer array of shape n × 14. Return raw indices, including zero-mass slots. The model pads those slots internally. This preserves the tie order of the fitted models.

## Private inputs and verification

In the commands below, ROOT denotes the directory containing the private phase subdirectories. The default fitted directory under it is `phase15_promotion_2026-12-20/witness/full`. Keep the complete folder private. Inference reads the model specification, donor archive, twelve fitted trees and one neural checkpoint. The two dose lanes each need a study table and packed fingerprint bank under `phase13_2026-12-18/competition/outputs`. The check lists the 19 paths, verifies the fitted artifact hashes and compares single and batched CPU inference on invented inputs. The tests require no research data.

```text
python -m unittest discover -s tests -p test_xv_witness.py
python research/witness/check.py --root ROOT
```

## Fit and reproduce

Run from the repository root after installing the source tree and research dependencies. The commands require the original private cross-fitted development stack, protein similarity matrices, reference ligands, group assignments and label banks. Replace ROOT, OUTPUT and NEW_FIT with local paths. Use a fresh output directory. The optional C++17 helper accelerates the 21,856-row neighbour search. Omit `--native` to use NumPy. On Windows name the shared library `nearest.dll`.

```text
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC research/witness/nearest.cpp -o OUTPUT/nearest.so
python research/witness/fit.py --root ROOT --directory NEW_FIT --native OUTPUT/nearest.so --device cuda --threads 2
python research/witness/check.py --root ROOT --directory NEW_FIT
python research/witness/replay.py --root ROOT --native OUTPUT/nearest.so --out OUTPUT/replay.json
```

The fit recovers the pre-pair scores if the private development cache is missing. It builds a private donor history from 18,324 historical and 3,532 ChEMBL 34 development molecules. Each training row retrieves only other folds and other publication components or scaffold groups in its own bank. Exact Morgan matches are excluded throughout. Positive labels override overlapping weak calls. The separate conditional head learns only from labelled outcomes. All four folds contribute to the new fit, with seed index four. The selected global coefficients are the original mean over the two saved `pure_global` searches. The historical fold policies remain unchanged.

For the replay, the historical neural environment and the tree environment used different tie-breaking at the boundary of the 14 extras. The code restores the recorded neural nominee coordinates, computes neural scores again from the saved weights and joins by protein. CUDA bfloat16 permits direct comparison with the original activations. Without CUDA, add `--saved-readers` to reuse those activations while recomputing the trees, acceptance, selection and dose correction. The standalone replay reports counts and differences. It never scores the new full fit on its own training labels.
